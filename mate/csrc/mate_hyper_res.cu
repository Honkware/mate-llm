// Native CUDA single-launch fused hyper-residual kernels for mate:
//   1. mate_cuda_hyper_gr4              - 4-branch Gated Residual (Qwen3.8-Flash-Next, rank r=320)
//   2. mate_cuda_hyper_ihc4             - 4-branch implicit Hyper-Connections (Hy4-Flash, Sinkhorn/convex)
//   3. mate_cuda_hyper_mega_mhc         - Single-Pass Mega-mHC (DeepSeek-V4.1, Sinkhorn doubly-stochastic)
//   4. mate_cuda_inkling_block_attn_res - 6-layer Block Attention Residual over depth history
//   5. mate_cuda_inkling_ctrl           - 4x rank-64 strict IEEE-754 non-FMA FP32 cross-pass controllers
//
// Targets sm_89 (Ada) and sm_120a (Blackwell) with zero local stack spills (STACK == 0)
// and full CUDA-Graph safety (zero host sync, optional pre-allocated output tensors).

#include "mate_hyper_res.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace mate_hyper {

namespace {

constexpr int HYPER_THREADS = 256;
constexpr int HYPER_WARPS = 8;
constexpr int HYPER_MAX_BRANCHES = 8;
constexpr int HYPER_MAX_HIST = 64;
constexpr int HYPER_MAX_SH_FLOATS = 11008;  // 44032 B <= 48 KB default static SMEM budget

// ---------------------------------------------------------------------------
// Scalar conversion & strict IEEE-754 non-FMA FP32 intrinsics
// ---------------------------------------------------------------------------

static inline int hyper_dtype_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported dtype (expected float32, float16, or bfloat16)");
    return 0;
}

__device__ __forceinline__ float hyper_load_f32(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ void hyper_store_f32(
    void* __restrict__ ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

__device__ __forceinline__ float hyper_load_sign(
    const void* __restrict__ ptr, int64_t idx, int sign_is_i8) {
    if (sign_is_i8) {
        return static_cast<float>(reinterpret_cast<const int8_t*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ float nofma_mul(float a, float b) {
    return __fmul_rn(a, b);
}

__device__ __forceinline__ float nofma_add(float a, float b) {
    return __fadd_rn(a, b);
}

__device__ __forceinline__ float nofma_sub(float a, float b) {
    return __fsub_rn(a, b);
}

__device__ __forceinline__ float hyper_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hyper_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float hyper_gate_act(float x, int gate_act) {
    if (gate_act == 1) return tanhf(x);
    if (gate_act == 2) return hyper_silu(x);
    return x;
}

__device__ __forceinline__ float hyper_select8(
    int idx,
    float r0, float r1, float r2, float r3,
    float r4, float r5, float r6, float r7) {
    float v = r0;
    if (idx == 1) v = r1;
    else if (idx == 2) v = r2;
    else if (idx == 3) v = r3;
    else if (idx == 4) v = r4;
    else if (idx == 5) v = r5;
    else if (idx == 6) v = r6;
    else if (idx == 7) v = r7;
    return v;
}

// ---------------------------------------------------------------------------
// Warp & 8-warp block reductions (standard and strict non-FMA)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, delta);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_nofma_f32(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v = nofma_add(v, __shfl_xor_sync(0xFFFFFFFFu, v, delta));
    }
    return v;
}

__device__ __forceinline__ float block_sum_f32(
    float local_v, float* sh_warp, int warp_id, int lane) {
    float w = warp_sum_f32(local_v);
    if (lane == 0) {
        sh_warp[warp_id] = w;
    }
    __syncthreads();
    if (warp_id == 0) {
        float acc = (lane < HYPER_WARPS) ? sh_warp[lane] : 0.0f;
        #pragma unroll
        for (int delta = 4; delta > 0; delta >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, delta);
        }
        if (lane == 0) {
            sh_warp[0] = acc;
        }
    }
    __syncthreads();
    return sh_warp[0];
}

__device__ __forceinline__ float block_sum_nofma_f32(
    float local_v, float* sh_warp, int warp_id, int lane) {
    float w = warp_sum_nofma_f32(local_v);
    if (lane == 0) {
        sh_warp[warp_id] = w;
    }
    __syncthreads();
    if (warp_id == 0) {
        float acc = (lane < HYPER_WARPS) ? sh_warp[lane] : 0.0f;
        #pragma unroll
        for (int delta = 4; delta > 0; delta >>= 1) {
            acc = nofma_add(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, delta));
        }
        if (lane == 0) {
            sh_warp[0] = acc;
        }
    }
    __syncthreads();
    return sh_warp[0];
}

// ---------------------------------------------------------------------------
// Sinkhorn-Knopp Birkhoff polytope & row-softmax projections in SMEM
// ---------------------------------------------------------------------------

__device__ __forceinline__ void hyper_sinkhorn_inplace(
    float* sh_m, int n, int iters, float sinkhorn_eps) {
    const int nn = n * n;
    float max_v = sh_m[0];
    for (int idx = 1; idx < nn; ++idx) {
        if (sh_m[idx] > max_v) {
            max_v = sh_m[idx];
        }
    }
    for (int idx = 0; idx < nn; ++idx) {
        sh_m[idx] = expf(sh_m[idx] - max_v);
    }
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < n; ++i) {
            const int row = i * n;
            float rsum = 0.0f;
            for (int j = 0; j < n; ++j) {
                rsum += sh_m[row + j];
            }
            const float inv_r = 1.0f / (rsum + sinkhorn_eps);
            for (int j = 0; j < n; ++j) {
                sh_m[row + j] *= inv_r;
            }
        }
        for (int j = 0; j < n; ++j) {
            float csum = 0.0f;
            for (int i = 0; i < n; ++i) {
                csum += sh_m[i * n + j];
            }
            const float inv_c = 1.0f / (csum + sinkhorn_eps);
            for (int i = 0; i < n; ++i) {
                sh_m[i * n + j] *= inv_c;
            }
        }
    }
}

__device__ __forceinline__ void hyper_row_softmax_inplace(float* sh_m, int n) {
    for (int i = 0; i < n; ++i) {
        const int row = i * n;
        float max_v = sh_m[row];
        for (int j = 1; j < n; ++j) {
            if (sh_m[row + j] > max_v) {
                max_v = sh_m[row + j];
            }
        }
        float rsum = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float e = expf(sh_m[row + j] - max_v);
            sh_m[row + j] = e;
            rsum += e;
        }
        const float inv_r = 1.0f / rsum;
        for (int j = 0; j < n; ++j) {
            sh_m[row + j] *= inv_r;
        }
    }
}

__device__ __forceinline__ void hyper_vec_softmax_inplace(float* sh_v, int n) {
    float max_v = sh_v[0];
    for (int i = 1; i < n; ++i) {
        if (sh_v[i] > max_v) {
            max_v = sh_v[i];
        }
    }
    float sum_e = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float e = expf(sh_v[i] - max_v);
        sh_v[i] = e;
        sum_e += e;
    }
    const float inv_s = 1.0f / sum_e;
    for (int i = 0; i < n; ++i) {
        sh_v[i] *= inv_s;
    }
}

// ---------------------------------------------------------------------------
// MATE warp-butterfly FWHT + per-subspace symmetric INT8 epilogue
// Matches mate_gemv_v2.cuh (v2_warp_store_i8_64 / v2_warp_store_i8_128) verbatim
// ---------------------------------------------------------------------------

__device__ __forceinline__ void hyper_fwht_64(float& v0, float& v1, int lane) {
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

__device__ __forceinline__ void hyper_fwht_128(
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

__device__ __forceinline__ void hyper_warp_store_i8_64(
    float v0, float v1, int lane, int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc) {
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    }
    const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) *dst_sc = sc;
    int q0 = static_cast<int>(rintf(v0 * inv));
    int q1 = static_cast<int>(rintf(v1 * inv));
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    const uint16_t pk =
        static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
        (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
    reinterpret_cast<uint16_t*>(dst_i8)[lane] = pk;
}

__device__ __forceinline__ void hyper_warp_store_i8_128(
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
    int q0 = static_cast<int>(rintf(v0 * inv));
    int q1 = static_cast<int>(rintf(v1 * inv));
    int q2 = static_cast<int>(rintf(v2 * inv));
    int q3 = static_cast<int>(rintf(v3 * inv));
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    q2 = max(-127, min(127, q2));
    q3 = max(-127, min(127, q3));
    const uint32_t pk =
        static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
    reinterpret_cast<uint32_t*>(dst_i8)[lane] = pk;
}

template <int SUBSPACE_DIM>
__device__ __forceinline__ void hyper_epilogue_rmsnorm_fwht_i8(
    const float* __restrict__ sh_x,
    void* __restrict__ x_norm_out,
    int64_t row_d_off,
    int out_dtype_code,
    const void* __restrict__ norm_weight,
    int64_t norm_w_off,
    int norm_w_dtype,
    bool apply_norm,
    float inv_rms,
    float weight_offset,
    const void* __restrict__ signs_in,
    int64_t signs_off,
    int sign_is_i8,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    int64_t row_pad_off,
    int64_t row_grp_off,
    int hidden_size,
    int n_groups,
    bool use_sh_x,
    int tid,
    int warp_id,
    int lane) {
    if (signs_in == nullptr) {
        if (!apply_norm) {
            return;
        }
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float xv = use_sh_x
                ? sh_x[d]
                : hyper_load_f32(x_norm_out, row_d_off + d, out_dtype_code);
            const float wv = hyper_load_f32(norm_weight, norm_w_off + d, norm_w_dtype) + weight_offset;
            hyper_store_f32(x_norm_out, row_d_off + d, xv * inv_rms * wv, out_dtype_code);
        }
        return;
    }

    for (int g = warp_id; g < n_groups; g += HYPER_WARPS) {
        const int col_base = g * SUBSPACE_DIM;
        if constexpr (SUBSPACE_DIM == 64) {
            const int c0 = col_base + lane * 2;
            const int c1 = c0 + 1;
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (c0 < hidden_size) {
                float xv = use_sh_x
                    ? sh_x[c0]
                    : hyper_load_f32(x_norm_out, row_d_off + c0, out_dtype_code);
                if (apply_norm) {
                    const float wv = hyper_load_f32(norm_weight, norm_w_off + c0, norm_w_dtype) + weight_offset;
                    xv = xv * inv_rms * wv;
                    hyper_store_f32(x_norm_out, row_d_off + c0, xv, out_dtype_code);
                }
                v0 = xv * hyper_load_sign(signs_in, signs_off + c0, sign_is_i8);
            }
            if (c1 < hidden_size) {
                float xv = use_sh_x
                    ? sh_x[c1]
                    : hyper_load_f32(x_norm_out, row_d_off + c1, out_dtype_code);
                if (apply_norm) {
                    const float wv = hyper_load_f32(norm_weight, norm_w_off + c1, norm_w_dtype) + weight_offset;
                    xv = xv * inv_rms * wv;
                    hyper_store_f32(x_norm_out, row_d_off + c1, xv, out_dtype_code);
                }
                v1 = xv * hyper_load_sign(signs_in, signs_off + c1, sign_is_i8);
            }
            hyper_fwht_64(v0, v1, lane);
            hyper_warp_store_i8_64(
                v0, v1, lane,
                x_i8_out + row_pad_off + col_base,
                x_scales_out + row_grp_off + g);
        } else {
            const int c0 = col_base + lane * 4;
            float v0 = 0.0f;
            float v1 = 0.0f;
            float v2 = 0.0f;
            float v3 = 0.0f;
            if (c0 + 0 < hidden_size) {
                float xv = use_sh_x
                    ? sh_x[c0 + 0]
                    : hyper_load_f32(x_norm_out, row_d_off + c0 + 0, out_dtype_code);
                if (apply_norm) {
                    const float wv = hyper_load_f32(norm_weight, norm_w_off + c0 + 0, norm_w_dtype) + weight_offset;
                    xv = xv * inv_rms * wv;
                    hyper_store_f32(x_norm_out, row_d_off + c0 + 0, xv, out_dtype_code);
                }
                v0 = xv * hyper_load_sign(signs_in, signs_off + c0 + 0, sign_is_i8);
            }
            if (c0 + 1 < hidden_size) {
                float xv = use_sh_x
                    ? sh_x[c0 + 1]
                    : hyper_load_f32(x_norm_out, row_d_off + c0 + 1, out_dtype_code);
                if (apply_norm) {
                    const float wv = hyper_load_f32(norm_weight, norm_w_off + c0 + 1, norm_w_dtype) + weight_offset;
                    xv = xv * inv_rms * wv;
                    hyper_store_f32(x_norm_out, row_d_off + c0 + 1, xv, out_dtype_code);
                }
                v1 = xv * hyper_load_sign(signs_in, signs_off + c0 + 1, sign_is_i8);
            }
            if (c0 + 2 < hidden_size) {
                float xv = use_sh_x
                    ? sh_x[c0 + 2]
                    : hyper_load_f32(x_norm_out, row_d_off + c0 + 2, out_dtype_code);
                if (apply_norm) {
                    const float wv = hyper_load_f32(norm_weight, norm_w_off + c0 + 2, norm_w_dtype) + weight_offset;
                    xv = xv * inv_rms * wv;
                    hyper_store_f32(x_norm_out, row_d_off + c0 + 2, xv, out_dtype_code);
                }
                v2 = xv * hyper_load_sign(signs_in, signs_off + c0 + 2, sign_is_i8);
            }
            if (c0 + 3 < hidden_size) {
                float xv = use_sh_x
                    ? sh_x[c0 + 3]
                    : hyper_load_f32(x_norm_out, row_d_off + c0 + 3, out_dtype_code);
                if (apply_norm) {
                    const float wv = hyper_load_f32(norm_weight, norm_w_off + c0 + 3, norm_w_dtype) + weight_offset;
                    xv = xv * inv_rms * wv;
                    hyper_store_f32(x_norm_out, row_d_off + c0 + 3, xv, out_dtype_code);
                }
                v3 = xv * hyper_load_sign(signs_in, signs_off + c0 + 3, sign_is_i8);
            }
            hyper_fwht_128(v0, v1, v2, v3, lane);
            hyper_warp_store_i8_128(
                v0, v1, v2, v3, lane,
                x_i8_out + row_pad_off + col_base,
                x_scales_out + row_grp_off + g);
        }
    }
}

// Shared multi-branch state update + combine + RMSNorm + optional FWHT-INT8 tail
// used by HYPER_GR4, HYPER_IHC4, and HYPER_MEGA_MHC.
template <int N_BRANCH, int SUBSPACE_DIM>
__device__ __forceinline__ void hyper_branch_update_and_epilogue(
    const void* __restrict__ h_state,
    const void* __restrict__ sublayer_out,
    void* __restrict__ h_state_out,
    void* __restrict__ x_norm_out,
    const void* __restrict__ norm_weight,
    const void* __restrict__ signs_in,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    const float* __restrict__ sh_g_pre,
    const float* __restrict__ sh_g_post,
    const float* __restrict__ sh_m_res,
    float* __restrict__ sh_warp,
    float* __restrict__ sh_x,
    int64_t m,
    int n_branches,
    int hidden_size,
    int padded_in,
    int n_groups,
    int state_dtype,
    int sub_dtype,
    int norm_w_dtype,
    int sign_is_i8,
    float eps,
    float weight_offset,
    bool combine_after_update,
    bool use_sh_x,
    int tid,
    int warp_id,
    int lane) {
    const int64_t state_row_off = m * static_cast<int64_t>(n_branches) * hidden_size;
    const int64_t d_row_off = m * static_cast<int64_t>(hidden_size);
    const int64_t pad_row_off = m * static_cast<int64_t>(padded_in);
    const int64_t grp_row_off = m * static_cast<int64_t>(n_groups);

    float local_sq = 0.0f;

    if constexpr (N_BRANCH == 4) {
        const float gp0 = sh_g_pre[0];
        const float gp1 = sh_g_pre[1];
        const float gp2 = sh_g_pre[2];
        const float gp3 = sh_g_pre[3];
        const float go0 = sh_g_post[0];
        const float go1 = sh_g_post[1];
        const float go2 = sh_g_post[2];
        const float go3 = sh_g_post[3];

        const float m00 = sh_m_res[0],  m01 = sh_m_res[1],  m02 = sh_m_res[2],  m03 = sh_m_res[3];
        const float m10 = sh_m_res[4],  m11 = sh_m_res[5],  m12 = sh_m_res[6],  m13 = sh_m_res[7];
        const float m20 = sh_m_res[8],  m21 = sh_m_res[9],  m22 = sh_m_res[10], m23 = sh_m_res[11];
        const float m30 = sh_m_res[12], m31 = sh_m_res[13], m32 = sh_m_res[14], m33 = sh_m_res[15];

        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float h0 = hyper_load_f32(h_state, state_row_off + 0 * static_cast<int64_t>(hidden_size) + d, state_dtype);
            const float h1 = hyper_load_f32(h_state, state_row_off + 1 * static_cast<int64_t>(hidden_size) + d, state_dtype);
            const float h2 = hyper_load_f32(h_state, state_row_off + 2 * static_cast<int64_t>(hidden_size) + d, state_dtype);
            const float h3 = hyper_load_f32(h_state, state_row_off + 3 * static_cast<int64_t>(hidden_size) + d, state_dtype);
            const float sv = (sublayer_out != nullptr)
                ? hyper_load_f32(sublayer_out, d_row_off + d, sub_dtype)
                : 0.0f;

            const float y0 = fmaf(go0, sv, fmaf(m00, h0, fmaf(m01, h1, fmaf(m02, h2, m03 * h3))));
            const float y1 = fmaf(go1, sv, fmaf(m10, h0, fmaf(m11, h1, fmaf(m12, h2, m13 * h3))));
            const float y2 = fmaf(go2, sv, fmaf(m20, h0, fmaf(m21, h1, fmaf(m22, h2, m23 * h3))));
            const float y3 = fmaf(go3, sv, fmaf(m30, h0, fmaf(m31, h1, fmaf(m32, h2, m33 * h3))));

            hyper_store_f32(h_state_out, state_row_off + 0 * static_cast<int64_t>(hidden_size) + d, y0, state_dtype);
            hyper_store_f32(h_state_out, state_row_off + 1 * static_cast<int64_t>(hidden_size) + d, y1, state_dtype);
            hyper_store_f32(h_state_out, state_row_off + 2 * static_cast<int64_t>(hidden_size) + d, y2, state_dtype);
            hyper_store_f32(h_state_out, state_row_off + 3 * static_cast<int64_t>(hidden_size) + d, y3, state_dtype);

            const float c0 = combine_after_update ? y0 : h0;
            const float c1 = combine_after_update ? y1 : h1;
            const float c2 = combine_after_update ? y2 : h2;
            const float c3 = combine_after_update ? y3 : h3;
            const float x_comb = fmaf(gp0, c0, fmaf(gp1, c1, fmaf(gp2, c2, gp3 * c3)));

            if (use_sh_x) {
                sh_x[d] = x_comb;
            } else {
                hyper_store_f32(x_norm_out, d_row_off + d, x_comb, state_dtype);
            }
            local_sq = fmaf(x_comb, x_comb, local_sq);
        }
    } else {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float h0 = (0 < n_branches) ? hyper_load_f32(h_state, state_row_off + 0 * static_cast<int64_t>(hidden_size) + d, state_dtype) : 0.0f;
            const float h1 = (1 < n_branches) ? hyper_load_f32(h_state, state_row_off + 1 * static_cast<int64_t>(hidden_size) + d, state_dtype) : 0.0f;
            const float h2 = (2 < n_branches) ? hyper_load_f32(h_state, state_row_off + 2 * static_cast<int64_t>(hidden_size) + d, state_dtype) : 0.0f;
            const float h3 = (3 < n_branches) ? hyper_load_f32(h_state, state_row_off + 3 * static_cast<int64_t>(hidden_size) + d, state_dtype) : 0.0f;
            const float h4 = (4 < n_branches) ? hyper_load_f32(h_state, state_row_off + 4 * static_cast<int64_t>(hidden_size) + d, state_dtype) : 0.0f;
            const float h5 = (5 < n_branches) ? hyper_load_f32(h_state, state_row_off + 5 * static_cast<int64_t>(hidden_size) + d, state_dtype) : 0.0f;
            const float h6 = (6 < n_branches) ? hyper_load_f32(h_state, state_row_off + 6 * static_cast<int64_t>(hidden_size) + d, state_dtype) : 0.0f;
            const float h7 = (7 < n_branches) ? hyper_load_f32(h_state, state_row_off + 7 * static_cast<int64_t>(hidden_size) + d, state_dtype) : 0.0f;
            const float sv = (sublayer_out != nullptr)
                ? hyper_load_f32(sublayer_out, d_row_off + d, sub_dtype)
                : 0.0f;

            float x_comb = 0.0f;
            for (int i = 0; i < n_branches; ++i) {
                float yi = sh_g_post[i] * sv;
                const int m_row = i * n_branches;
                for (int j = 0; j < n_branches; ++j) {
                    const float hj = hyper_select8(j, h0, h1, h2, h3, h4, h5, h6, h7);
                    yi = fmaf(sh_m_res[m_row + j], hj, yi);
                }
                hyper_store_f32(
                    h_state_out,
                    state_row_off + static_cast<int64_t>(i) * hidden_size + d,
                    yi,
                    state_dtype);
                const float ci = combine_after_update
                    ? yi
                    : hyper_select8(i, h0, h1, h2, h3, h4, h5, h6, h7);
                x_comb = fmaf(sh_g_pre[i], ci, x_comb);
            }

            if (use_sh_x) {
                sh_x[d] = x_comb;
            } else {
                hyper_store_f32(x_norm_out, d_row_off + d, x_comb, state_dtype);
            }
            local_sq = fmaf(x_comb, x_comb, local_sq);
        }
    }

    const float total_sq = block_sum_f32(local_sq, sh_warp, warp_id, lane);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

    hyper_epilogue_rmsnorm_fwht_i8<SUBSPACE_DIM>(
        sh_x, x_norm_out, d_row_off, state_dtype,
        norm_weight, 0, norm_w_dtype, true, inv_rms, weight_offset,
        signs_in, 0, sign_is_i8, x_i8_out, x_scales_out,
        pad_row_off, grp_row_off, hidden_size, n_groups,
        use_sh_x, tid, warp_id, lane);
}

// ===========================================================================
// Kernel 1: HYPER_GR4 (Qwen3.8-Flash-Next 4-branch Gated Residual, r=320)
// ===========================================================================

template <int N_BRANCH, int SUBSPACE_DIM>
__global__ __launch_bounds__(HYPER_THREADS, 2) void hyper_gr4_kernel(
    const void* __restrict__ h_state,
    const void* __restrict__ sublayer_out,
    const void* __restrict__ w_down,
    const void* __restrict__ w_up,
    const void* __restrict__ b_pre,
    const void* __restrict__ b_post,
    const void* __restrict__ b_res,
    const float* __restrict__ alpha_scales,
    const void* __restrict__ norm_weight,
    const void* __restrict__ signs_in,
    void* __restrict__ h_state_out,
    void* __restrict__ x_norm_out,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    float* __restrict__ gates_out,
    int n_branches,
    int hidden_size,
    int rank_r,
    int d_in,
    int padded_in,
    int n_groups,
    int state_dtype,
    int sub_dtype,
    int w_down_dtype,
    int w_up_dtype,
    int b_pre_dtype,
    int b_post_dtype,
    int b_res_dtype,
    int norm_w_dtype,
    int sign_is_i8,
    float eps,
    float weight_offset,
    int gate_act,
    bool combine_after_update,
    bool use_sh_x) {
    extern __shared__ float sh_dyn[];
    __shared__ float sh_warp[HYPER_WARPS];
    __shared__ float sh_g_pre[HYPER_MAX_BRANCHES];
    __shared__ float sh_g_post[HYPER_MAX_BRANCHES];
    __shared__ float sh_m_res[HYPER_MAX_BRANCHES * HYPER_MAX_BRANCHES];

    const int r_aligned = ((rank_r + 3) / 4) * 4;
    float* sh_z = sh_dyn;
    float* sh_x = sh_dyn + r_aligned;

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t state_row_off = m * static_cast<int64_t>(n_branches) * hidden_size;
    const bool flat_mode = (d_in == n_branches * hidden_size);
    const float inv_n = 1.0f / static_cast<float>(n_branches);

    // Step 1: RMSNorm factor over flattened [N, D] or branch-mean [D]
    float sq_state = 0.0f;
    if (flat_mode) {
        for (int idx = tid; idx < d_in; idx += HYPER_THREADS) {
            const float v = hyper_load_f32(h_state, state_row_off + idx, state_dtype);
            sq_state = fmaf(v, v, sq_state);
        }
    } else {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            float acc = 0.0f;
            for (int n = 0; n < n_branches; ++n) {
                acc += hyper_load_f32(
                    h_state, state_row_off + static_cast<int64_t>(n) * hidden_size + d, state_dtype);
            }
            const float hbar = acc * inv_n;
            sq_state = fmaf(hbar, hbar, sq_state);
        }
    }
    const float total_sq_state = block_sum_f32(sq_state, sh_warp, warp_id, lane);
    const float inv_rms_state = rsqrtf(total_sq_state / static_cast<float>(d_in) + eps);

    // Step 2: Low-rank dynamic projection z = act(inv_rms_state * (W_down @ u))
    for (int k = warp_id; k < rank_r; k += HYPER_WARPS) {
        const int64_t w_row = static_cast<int64_t>(k) * d_in;
        float dot = 0.0f;
        if (flat_mode) {
            for (int j = lane; j < d_in; j += 32) {
                const float uv = hyper_load_f32(h_state, state_row_off + j, state_dtype);
                const float wv = hyper_load_f32(w_down, w_row + j, w_down_dtype);
                dot = fmaf(wv, uv, dot);
            }
        } else {
            for (int d = lane; d < hidden_size; d += 32) {
                float acc = 0.0f;
                for (int n = 0; n < n_branches; ++n) {
                    acc += hyper_load_f32(
                        h_state, state_row_off + static_cast<int64_t>(n) * hidden_size + d, state_dtype);
                }
                const float hbar = acc * inv_n;
                const float wv = hyper_load_f32(w_down, w_row + d, w_down_dtype);
                dot = fmaf(wv, hbar, dot);
            }
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) {
            sh_z[k] = hyper_gate_act(dot * inv_rms_state, gate_act);
        }
    }
    __syncthreads();

    // Step 3: Up-project rank-r bottleneck to pre/post/res branch gates
    const int n_gates = 2 * n_branches + n_branches * n_branches;
    const float a_pre = alpha_scales[0];
    const float a_post = alpha_scales[1];
    const float a_res = alpha_scales[2];

    for (int g = warp_id; g < n_gates; g += HYPER_WARPS) {
        const int64_t u_row = static_cast<int64_t>(g) * rank_r;
        float dot = 0.0f;
        for (int k = lane; k < rank_r; k += 32) {
            dot = fmaf(hyper_load_f32(w_up, u_row + k, w_up_dtype), sh_z[k], dot);
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) {
            if (g < n_branches) {
                const float b = hyper_load_f32(b_pre, g, b_pre_dtype);
                sh_g_pre[g] = hyper_sigmoid(fmaf(a_pre, dot, b));
            } else if (g < 2 * n_branches) {
                const int idx = g - n_branches;
                const float b = hyper_load_f32(b_post, idx, b_post_dtype);
                sh_g_post[idx] = 2.0f * hyper_sigmoid(fmaf(a_post, dot, b));
            } else {
                const int ij = g - 2 * n_branches;
                const int ri = ij / n_branches;
                const int rj = ij - ri * n_branches;
                const float b = hyper_load_f32(b_res, ij, b_res_dtype);
                const float eye = (ri == rj) ? 1.0f : 0.0f;
                sh_m_res[ij] = eye + tanhf(fmaf(a_res, dot, b));
            }
        }
    }
    __syncthreads();

    if (gates_out != nullptr && tid < n_gates) {
        const int64_t g_off = m * static_cast<int64_t>(n_gates) + tid;
        if (tid < n_branches) {
            gates_out[g_off] = sh_g_pre[tid];
        } else if (tid < 2 * n_branches) {
            gates_out[g_off] = sh_g_post[tid - n_branches];
        } else {
            gates_out[g_off] = sh_m_res[tid - 2 * n_branches];
        }
    }

    // Step 4: Fused state update + branch combine + RMSNorm + optional FWHT-INT8
    hyper_branch_update_and_epilogue<N_BRANCH, SUBSPACE_DIM>(
        h_state, sublayer_out, h_state_out, x_norm_out,
        norm_weight, signs_in, x_i8_out, x_scales_out,
        sh_g_pre, sh_g_post, sh_m_res, sh_warp, sh_x,
        m, n_branches, hidden_size, padded_in, n_groups,
        state_dtype, sub_dtype, norm_w_dtype, sign_is_i8,
        eps, weight_offset, combine_after_update, use_sh_x,
        tid, warp_id, lane);
}

// ===========================================================================
// Kernel 2: HYPER_IHC4 (Hy4-Flash 4-branch implicit Hyper-Connections)
// ===========================================================================

template <int N_BRANCH, int SUBSPACE_DIM>
__global__ __launch_bounds__(HYPER_THREADS, 2) void hyper_ihc4_kernel(
    const void* __restrict__ h_state,
    const void* __restrict__ sublayer_out,
    const void* __restrict__ phi_width,
    const void* __restrict__ phi_pre,
    const void* __restrict__ phi_post,
    const void* __restrict__ b_width,
    const void* __restrict__ b_pre,
    const void* __restrict__ b_post,
    const float* __restrict__ alpha_scales,
    const void* __restrict__ norm_weight,
    const void* __restrict__ signs_in,
    void* __restrict__ h_state_out,
    void* __restrict__ x_norm_out,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    float* __restrict__ gates_out,
    int n_branches,
    int hidden_size,
    int padded_in,
    int n_groups,
    int state_dtype,
    int sub_dtype,
    int phi_w_dtype,
    int phi_pre_dtype,
    int phi_post_dtype,
    int b_w_dtype,
    int b_pre_dtype,
    int b_post_dtype,
    int norm_w_dtype,
    int sign_is_i8,
    float eps,
    float weight_offset,
    int sinkhorn_iters,
    float sinkhorn_eps,
    bool convex_pre,
    bool combine_after_update,
    bool use_sh_x) {
    extern __shared__ float sh_x[];
    __shared__ float sh_warp[HYPER_WARPS];
    __shared__ float sh_g_pre[HYPER_MAX_BRANCHES];
    __shared__ float sh_g_post[HYPER_MAX_BRANCHES];
    __shared__ float sh_m_res[HYPER_MAX_BRANCHES * HYPER_MAX_BRANCHES];

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t state_row_off = m * static_cast<int64_t>(n_branches) * hidden_size;
    const float a_pre = alpha_scales[0];
    const float a_post = alpha_scales[1];
    const float a_width = alpha_scales[2];

    if constexpr (N_BRANCH == 4) {
        __shared__ float sh_red[HYPER_WARPS][28];
        __shared__ float sh_tot[28];

        const int64_t h_stride = static_cast<int64_t>(hidden_size);
        const int64_t br0 = state_row_off;
        const int64_t br1 = br0 + h_stride;
        const int64_t br2 = br1 + h_stride;
        const int64_t br3 = br2 + h_stride;

        float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
        float pre0 = 0.0f, pre1 = 0.0f, pre2 = 0.0f, pre3 = 0.0f;
        float post0 = 0.0f, post1 = 0.0f, post2 = 0.0f, post3 = 0.0f;
        float w00 = 0.0f, w01 = 0.0f, w02 = 0.0f, w03 = 0.0f;
        float w10 = 0.0f, w11 = 0.0f, w12 = 0.0f, w13 = 0.0f;
        float w20 = 0.0f, w21 = 0.0f, w22 = 0.0f, w23 = 0.0f;
        float w30 = 0.0f, w31 = 0.0f, w32 = 0.0f, w33 = 0.0f;

        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float h0 = hyper_load_f32(h_state, br0 + d, state_dtype);
            const float h1 = hyper_load_f32(h_state, br1 + d, state_dtype);
            const float h2 = hyper_load_f32(h_state, br2 + d, state_dtype);
            const float h3 = hyper_load_f32(h_state, br3 + d, state_dtype);
            const float pp = hyper_load_f32(phi_pre, d, phi_pre_dtype);
            const float po = hyper_load_f32(phi_post, d, phi_post_dtype);
            const int64_t pw_row = static_cast<int64_t>(d) * 4;
            const float pw0 = hyper_load_f32(phi_width, pw_row + 0, phi_w_dtype);
            const float pw1 = hyper_load_f32(phi_width, pw_row + 1, phi_w_dtype);
            const float pw2 = hyper_load_f32(phi_width, pw_row + 2, phi_w_dtype);
            const float pw3 = hyper_load_f32(phi_width, pw_row + 3, phi_w_dtype);

            sq0 = fmaf(h0, h0, sq0);
            sq1 = fmaf(h1, h1, sq1);
            sq2 = fmaf(h2, h2, sq2);
            sq3 = fmaf(h3, h3, sq3);

            pre0 = fmaf(h0, pp, pre0);
            pre1 = fmaf(h1, pp, pre1);
            pre2 = fmaf(h2, pp, pre2);
            pre3 = fmaf(h3, pp, pre3);

            post0 = fmaf(h0, po, post0);
            post1 = fmaf(h1, po, post1);
            post2 = fmaf(h2, po, post2);
            post3 = fmaf(h3, po, post3);

            w00 = fmaf(h0, pw0, w00); w01 = fmaf(h0, pw1, w01); w02 = fmaf(h0, pw2, w02); w03 = fmaf(h0, pw3, w03);
            w10 = fmaf(h1, pw0, w10); w11 = fmaf(h1, pw1, w11); w12 = fmaf(h1, pw2, w12); w13 = fmaf(h1, pw3, w13);
            w20 = fmaf(h2, pw0, w20); w21 = fmaf(h2, pw1, w21); w22 = fmaf(h2, pw2, w22); w23 = fmaf(h2, pw3, w23);
            w30 = fmaf(h3, pw0, w30); w31 = fmaf(h3, pw1, w31); w32 = fmaf(h3, pw2, w32); w33 = fmaf(h3, pw3, w33);
        }

        const float r0 = warp_sum_f32(sq0);
        const float r1 = warp_sum_f32(sq1);
        const float r2 = warp_sum_f32(sq2);
        const float r3 = warp_sum_f32(sq3);
        const float r4 = warp_sum_f32(pre0);
        const float r5 = warp_sum_f32(pre1);
        const float r6 = warp_sum_f32(pre2);
        const float r7 = warp_sum_f32(pre3);
        const float r8 = warp_sum_f32(post0);
        const float r9 = warp_sum_f32(post1);
        const float r10 = warp_sum_f32(post2);
        const float r11 = warp_sum_f32(post3);
        const float r12 = warp_sum_f32(w00);
        const float r13 = warp_sum_f32(w01);
        const float r14 = warp_sum_f32(w02);
        const float r15 = warp_sum_f32(w03);
        const float r16 = warp_sum_f32(w10);
        const float r17 = warp_sum_f32(w11);
        const float r18 = warp_sum_f32(w12);
        const float r19 = warp_sum_f32(w13);
        const float r20 = warp_sum_f32(w20);
        const float r21 = warp_sum_f32(w21);
        const float r22 = warp_sum_f32(w22);
        const float r23 = warp_sum_f32(w23);
        const float r24 = warp_sum_f32(w30);
        const float r25 = warp_sum_f32(w31);
        const float r26 = warp_sum_f32(w32);
        const float r27 = warp_sum_f32(w33);

        if (lane == 0) {
            sh_red[warp_id][0] = r0;   sh_red[warp_id][1] = r1;   sh_red[warp_id][2] = r2;   sh_red[warp_id][3] = r3;
            sh_red[warp_id][4] = r4;   sh_red[warp_id][5] = r5;   sh_red[warp_id][6] = r6;   sh_red[warp_id][7] = r7;
            sh_red[warp_id][8] = r8;   sh_red[warp_id][9] = r9;   sh_red[warp_id][10] = r10; sh_red[warp_id][11] = r11;
            sh_red[warp_id][12] = r12; sh_red[warp_id][13] = r13; sh_red[warp_id][14] = r14; sh_red[warp_id][15] = r15;
            sh_red[warp_id][16] = r16; sh_red[warp_id][17] = r17; sh_red[warp_id][18] = r18; sh_red[warp_id][19] = r19;
            sh_red[warp_id][20] = r20; sh_red[warp_id][21] = r21; sh_red[warp_id][22] = r22; sh_red[warp_id][23] = r23;
            sh_red[warp_id][24] = r24; sh_red[warp_id][25] = r25; sh_red[warp_id][26] = r26; sh_red[warp_id][27] = r27;
        }
        __syncthreads();

        if (tid < 28) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < HYPER_WARPS; ++w) {
                acc += sh_red[w][tid];
            }
            sh_tot[tid] = acc;
        }
        __syncthreads();

        if (tid == 0) {
            const float h_f = static_cast<float>(hidden_size);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float inv_rms_i = rsqrtf(sh_tot[i] / h_f + eps);
                const float bp = hyper_load_f32(b_pre, i, b_pre_dtype);
                const float bo = hyper_load_f32(b_post, i, b_post_dtype);
                sh_g_pre[i] = fmaf(a_pre, sh_tot[4 + i] * inv_rms_i, bp);
                sh_g_post[i] = 2.0f * hyper_sigmoid(fmaf(a_post, sh_tot[8 + i] * inv_rms_i, bo));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ij = i * 4 + j;
                    const float bw = hyper_load_f32(b_width, ij, b_w_dtype);
                    sh_m_res[ij] = fmaf(a_width, sh_tot[12 + ij] * inv_rms_i, bw);
                }
            }
            if (convex_pre) {
                hyper_vec_softmax_inplace(sh_g_pre, 4);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sh_g_pre[i] = hyper_sigmoid(sh_g_pre[i]);
                }
            }
            if (sinkhorn_iters > 0) {
                hyper_sinkhorn_inplace(sh_m_res, 4, sinkhorn_iters, sinkhorn_eps);
            } else {
                hyper_row_softmax_inplace(sh_m_res, 4);
            }
        }
        __syncthreads();
    } else {
        for (int i = 0; i < n_branches; ++i) {
            const int64_t br_off = state_row_off + static_cast<int64_t>(i) * hidden_size;
            float loc_sq = 0.0f;
            float loc_pre = 0.0f;
            float loc_post = 0.0f;
            float loc_w0 = 0.0f, loc_w1 = 0.0f, loc_w2 = 0.0f, loc_w3 = 0.0f;
            float loc_w4 = 0.0f, loc_w5 = 0.0f, loc_w6 = 0.0f, loc_w7 = 0.0f;

            for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
                const float hv = hyper_load_f32(h_state, br_off + d, state_dtype);
                loc_sq = fmaf(hv, hv, loc_sq);
                loc_pre = fmaf(hv, hyper_load_f32(phi_pre, d, phi_pre_dtype), loc_pre);
                loc_post = fmaf(hv, hyper_load_f32(phi_post, d, phi_post_dtype), loc_post);

                const int64_t pw_row = static_cast<int64_t>(d) * n_branches;
                if (0 < n_branches) loc_w0 = fmaf(hv, hyper_load_f32(phi_width, pw_row + 0, phi_w_dtype), loc_w0);
                if (1 < n_branches) loc_w1 = fmaf(hv, hyper_load_f32(phi_width, pw_row + 1, phi_w_dtype), loc_w1);
                if (2 < n_branches) loc_w2 = fmaf(hv, hyper_load_f32(phi_width, pw_row + 2, phi_w_dtype), loc_w2);
                if (3 < n_branches) loc_w3 = fmaf(hv, hyper_load_f32(phi_width, pw_row + 3, phi_w_dtype), loc_w3);
                if (4 < n_branches) loc_w4 = fmaf(hv, hyper_load_f32(phi_width, pw_row + 4, phi_w_dtype), loc_w4);
                if (5 < n_branches) loc_w5 = fmaf(hv, hyper_load_f32(phi_width, pw_row + 5, phi_w_dtype), loc_w5);
                if (6 < n_branches) loc_w6 = fmaf(hv, hyper_load_f32(phi_width, pw_row + 6, phi_w_dtype), loc_w6);
                if (7 < n_branches) loc_w7 = fmaf(hv, hyper_load_f32(phi_width, pw_row + 7, phi_w_dtype), loc_w7);
            }

            const float tot_sq = block_sum_f32(loc_sq, sh_warp, warp_id, lane);
            const float inv_rms_i = rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);

            const float tot_pre = block_sum_f32(loc_pre, sh_warp, warp_id, lane);
            const float tot_post = block_sum_f32(loc_post, sh_warp, warp_id, lane);
            if (tid == 0) {
                const float bp = hyper_load_f32(b_pre, i, b_pre_dtype);
                const float bo = hyper_load_f32(b_post, i, b_post_dtype);
                sh_g_pre[i] = fmaf(a_pre, tot_pre * inv_rms_i, bp);
                sh_g_post[i] = 2.0f * hyper_sigmoid(fmaf(a_post, tot_post * inv_rms_i, bo));
            }

            for (int j = 0; j < n_branches; ++j) {
                const float loc_wj = hyper_select8(
                    j, loc_w0, loc_w1, loc_w2, loc_w3, loc_w4, loc_w5, loc_w6, loc_w7);
                const float tot_wj = block_sum_f32(loc_wj, sh_warp, warp_id, lane);
                if (tid == 0) {
                    const int ij = i * n_branches + j;
                    const float bw = hyper_load_f32(b_width, ij, b_w_dtype);
                    sh_m_res[ij] = fmaf(a_width, tot_wj * inv_rms_i, bw);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            if (convex_pre) {
                hyper_vec_softmax_inplace(sh_g_pre, n_branches);
            } else {
                for (int i = 0; i < n_branches; ++i) {
                    sh_g_pre[i] = hyper_sigmoid(sh_g_pre[i]);
                }
            }
            if (sinkhorn_iters > 0) {
                hyper_sinkhorn_inplace(sh_m_res, n_branches, sinkhorn_iters, sinkhorn_eps);
            } else {
                hyper_row_softmax_inplace(sh_m_res, n_branches);
            }
        }
        __syncthreads();
    }

    const int n_gates = 2 * n_branches + n_branches * n_branches;
    if (gates_out != nullptr && tid < n_gates) {
        const int64_t g_off = m * static_cast<int64_t>(n_gates) + tid;
        if (tid < n_branches) {
            gates_out[g_off] = sh_g_pre[tid];
        } else if (tid < 2 * n_branches) {
            gates_out[g_off] = sh_g_post[tid - n_branches];
        } else {
            gates_out[g_off] = sh_m_res[tid - 2 * n_branches];
        }
    }

    hyper_branch_update_and_epilogue<N_BRANCH, SUBSPACE_DIM>(
        h_state, sublayer_out, h_state_out, x_norm_out,
        norm_weight, signs_in, x_i8_out, x_scales_out,
        sh_g_pre, sh_g_post, sh_m_res, sh_warp, sh_x,
        m, n_branches, hidden_size, padded_in, n_groups,
        state_dtype, sub_dtype, norm_w_dtype, sign_is_i8,
        eps, weight_offset, combine_after_update, use_sh_x,
        tid, warp_id, lane);
}

// Multi-CTA stage-1 reduction for 4-branch IHC4 at small batch_m (e.g. M=1).
// Splits the hidden_size dot products across gridDim.x CTAs so all 12+ tiles
// of H=3072 stream in parallel across SMs instead of serializing on 1 CTA.
__global__ __launch_bounds__(HYPER_THREADS, 4) void hyper_ihc4_reduce4_kernel(
    const void* __restrict__ h_state,
    const void* __restrict__ phi_width,
    const void* __restrict__ phi_pre,
    const void* __restrict__ phi_post,
    float* __restrict__ partials,
    int hidden_size,
    int state_dtype,
    int phi_w_dtype,
    int phi_pre_dtype,
    int phi_post_dtype) {
    __shared__ float sh_red[HYPER_WARPS][28];

    const int bx = static_cast<int>(blockIdx.x);
    const int c_blocks = static_cast<int>(gridDim.x);
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t h_stride = static_cast<int64_t>(hidden_size);
    const int64_t br0 = m * 4 * h_stride;
    const int64_t br1 = br0 + h_stride;
    const int64_t br2 = br1 + h_stride;
    const int64_t br3 = br2 + h_stride;

    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    float pre0 = 0.0f, pre1 = 0.0f, pre2 = 0.0f, pre3 = 0.0f;
    float post0 = 0.0f, post1 = 0.0f, post2 = 0.0f, post3 = 0.0f;
    float w00 = 0.0f, w01 = 0.0f, w02 = 0.0f, w03 = 0.0f;
    float w10 = 0.0f, w11 = 0.0f, w12 = 0.0f, w13 = 0.0f;
    float w20 = 0.0f, w21 = 0.0f, w22 = 0.0f, w23 = 0.0f;
    float w30 = 0.0f, w31 = 0.0f, w32 = 0.0f, w33 = 0.0f;

    const int d_stride = c_blocks * HYPER_THREADS;
    for (int d = bx * HYPER_THREADS + tid; d < hidden_size; d += d_stride) {
        const float h0 = hyper_load_f32(h_state, br0 + d, state_dtype);
        const float h1 = hyper_load_f32(h_state, br1 + d, state_dtype);
        const float h2 = hyper_load_f32(h_state, br2 + d, state_dtype);
        const float h3 = hyper_load_f32(h_state, br3 + d, state_dtype);
        const float pp = hyper_load_f32(phi_pre, d, phi_pre_dtype);
        const float po = hyper_load_f32(phi_post, d, phi_post_dtype);
        const int64_t pw_row = static_cast<int64_t>(d) * 4;
        const float pw0 = hyper_load_f32(phi_width, pw_row + 0, phi_w_dtype);
        const float pw1 = hyper_load_f32(phi_width, pw_row + 1, phi_w_dtype);
        const float pw2 = hyper_load_f32(phi_width, pw_row + 2, phi_w_dtype);
        const float pw3 = hyper_load_f32(phi_width, pw_row + 3, phi_w_dtype);

        sq0 = fmaf(h0, h0, sq0);
        sq1 = fmaf(h1, h1, sq1);
        sq2 = fmaf(h2, h2, sq2);
        sq3 = fmaf(h3, h3, sq3);

        pre0 = fmaf(h0, pp, pre0);
        pre1 = fmaf(h1, pp, pre1);
        pre2 = fmaf(h2, pp, pre2);
        pre3 = fmaf(h3, pp, pre3);

        post0 = fmaf(h0, po, post0);
        post1 = fmaf(h1, po, post1);
        post2 = fmaf(h2, po, post2);
        post3 = fmaf(h3, po, post3);

        w00 = fmaf(h0, pw0, w00); w01 = fmaf(h0, pw1, w01); w02 = fmaf(h0, pw2, w02); w03 = fmaf(h0, pw3, w03);
        w10 = fmaf(h1, pw0, w10); w11 = fmaf(h1, pw1, w11); w12 = fmaf(h1, pw2, w12); w13 = fmaf(h1, pw3, w13);
        w20 = fmaf(h2, pw0, w20); w21 = fmaf(h2, pw1, w21); w22 = fmaf(h2, pw2, w22); w23 = fmaf(h2, pw3, w23);
        w30 = fmaf(h3, pw0, w30); w31 = fmaf(h3, pw1, w31); w32 = fmaf(h3, pw2, w32); w33 = fmaf(h3, pw3, w33);
    }

    const float r0 = warp_sum_f32(sq0);
    const float r1 = warp_sum_f32(sq1);
    const float r2 = warp_sum_f32(sq2);
    const float r3 = warp_sum_f32(sq3);
    const float r4 = warp_sum_f32(pre0);
    const float r5 = warp_sum_f32(pre1);
    const float r6 = warp_sum_f32(pre2);
    const float r7 = warp_sum_f32(pre3);
    const float r8 = warp_sum_f32(post0);
    const float r9 = warp_sum_f32(post1);
    const float r10 = warp_sum_f32(post2);
    const float r11 = warp_sum_f32(post3);
    const float r12 = warp_sum_f32(w00);
    const float r13 = warp_sum_f32(w01);
    const float r14 = warp_sum_f32(w02);
    const float r15 = warp_sum_f32(w03);
    const float r16 = warp_sum_f32(w10);
    const float r17 = warp_sum_f32(w11);
    const float r18 = warp_sum_f32(w12);
    const float r19 = warp_sum_f32(w13);
    const float r20 = warp_sum_f32(w20);
    const float r21 = warp_sum_f32(w21);
    const float r22 = warp_sum_f32(w22);
    const float r23 = warp_sum_f32(w23);
    const float r24 = warp_sum_f32(w30);
    const float r25 = warp_sum_f32(w31);
    const float r26 = warp_sum_f32(w32);
    const float r27 = warp_sum_f32(w33);

    if (lane == 0) {
        sh_red[warp_id][0] = r0;   sh_red[warp_id][1] = r1;   sh_red[warp_id][2] = r2;   sh_red[warp_id][3] = r3;
        sh_red[warp_id][4] = r4;   sh_red[warp_id][5] = r5;   sh_red[warp_id][6] = r6;   sh_red[warp_id][7] = r7;
        sh_red[warp_id][8] = r8;   sh_red[warp_id][9] = r9;   sh_red[warp_id][10] = r10; sh_red[warp_id][11] = r11;
        sh_red[warp_id][12] = r12; sh_red[warp_id][13] = r13; sh_red[warp_id][14] = r14; sh_red[warp_id][15] = r15;
        sh_red[warp_id][16] = r16; sh_red[warp_id][17] = r17; sh_red[warp_id][18] = r18; sh_red[warp_id][19] = r19;
        sh_red[warp_id][20] = r20; sh_red[warp_id][21] = r21; sh_red[warp_id][22] = r22; sh_red[warp_id][23] = r23;
        sh_red[warp_id][24] = r24; sh_red[warp_id][25] = r25; sh_red[warp_id][26] = r26; sh_red[warp_id][27] = r27;
    }
    __syncthreads();

    if (tid < 28) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < HYPER_WARPS; ++w) {
            acc += sh_red[w][tid];
        }
        partials[(m * static_cast<int64_t>(c_blocks) + bx) * 28 + tid] = acc;
    }
}

template <int SUBSPACE_DIM>
__global__ __launch_bounds__(HYPER_THREADS, 2) void hyper_ihc4_apply4_kernel(
    const void* __restrict__ h_state,
    const void* __restrict__ sublayer_out,
    const float* __restrict__ partials,
    const void* __restrict__ b_width,
    const void* __restrict__ b_pre,
    const void* __restrict__ b_post,
    const float* __restrict__ alpha_scales,
    const void* __restrict__ norm_weight,
    const void* __restrict__ signs_in,
    void* __restrict__ h_state_out,
    void* __restrict__ x_norm_out,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    float* __restrict__ gates_out,
    int c_blocks,
    int hidden_size,
    int padded_in,
    int n_groups,
    int state_dtype,
    int sub_dtype,
    int b_w_dtype,
    int b_pre_dtype,
    int b_post_dtype,
    int norm_w_dtype,
    int sign_is_i8,
    float eps,
    float weight_offset,
    int sinkhorn_iters,
    float sinkhorn_eps,
    bool convex_pre,
    bool combine_after_update,
    bool use_sh_x) {
    extern __shared__ float sh_x[];
    __shared__ float sh_warp[HYPER_WARPS];
    __shared__ float sh_tot[28];
    __shared__ float sh_g_pre[4];
    __shared__ float sh_g_post[4];
    __shared__ float sh_m_res[16];

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (tid < 28) {
        const int64_t base = m * static_cast<int64_t>(c_blocks) * 28 + tid;
        float acc = 0.0f;
        for (int bx = 0; bx < c_blocks; ++bx) {
            acc += partials[base + static_cast<int64_t>(bx) * 28];
        }
        sh_tot[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        const float a_pre = alpha_scales[0];
        const float a_post = alpha_scales[1];
        const float a_width = alpha_scales[2];
        const float h_f = static_cast<float>(hidden_size);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float inv_rms_i = rsqrtf(sh_tot[i] / h_f + eps);
            const float bp = hyper_load_f32(b_pre, i, b_pre_dtype);
            const float bo = hyper_load_f32(b_post, i, b_post_dtype);
            sh_g_pre[i] = fmaf(a_pre, sh_tot[4 + i] * inv_rms_i, bp);
            sh_g_post[i] = 2.0f * hyper_sigmoid(fmaf(a_post, sh_tot[8 + i] * inv_rms_i, bo));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ij = i * 4 + j;
                const float bw = hyper_load_f32(b_width, ij, b_w_dtype);
                sh_m_res[ij] = fmaf(a_width, sh_tot[12 + ij] * inv_rms_i, bw);
            }
        }
        if (convex_pre) {
            hyper_vec_softmax_inplace(sh_g_pre, 4);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sh_g_pre[i] = hyper_sigmoid(sh_g_pre[i]);
            }
        }
        if (sinkhorn_iters > 0) {
            hyper_sinkhorn_inplace(sh_m_res, 4, sinkhorn_iters, sinkhorn_eps);
        } else {
            hyper_row_softmax_inplace(sh_m_res, 4);
        }
    }
    __syncthreads();

    if (gates_out != nullptr && tid < 24) {
        const int64_t g_off = m * 24 + tid;
        if (tid < 4) {
            gates_out[g_off] = sh_g_pre[tid];
        } else if (tid < 8) {
            gates_out[g_off] = sh_g_post[tid - 4];
        } else {
            gates_out[g_off] = sh_m_res[tid - 8];
        }
    }

    hyper_branch_update_and_epilogue<4, SUBSPACE_DIM>(
        h_state, sublayer_out, h_state_out, x_norm_out,
        norm_weight, signs_in, x_i8_out, x_scales_out,
        sh_g_pre, sh_g_post, sh_m_res, sh_warp, sh_x,
        m, 4, hidden_size, padded_in, n_groups,
        state_dtype, sub_dtype, norm_w_dtype, sign_is_i8,
        eps, weight_offset, combine_after_update, use_sh_x,
        tid, warp_id, lane);
}

// ===========================================================================
// Kernel 3: HYPER_MEGA_MHC (DeepSeek-V4.1 Single-Pass Mega-mHC)
// ===========================================================================

template <int N_BRANCH, int SUBSPACE_DIM>
__global__ __launch_bounds__(HYPER_THREADS, 2) void hyper_mega_mhc_kernel(
    const void* __restrict__ h_state,
    const void* __restrict__ sublayer_out,
    const void* __restrict__ phi_all,
    const void* __restrict__ b_pre,
    const void* __restrict__ b_post,
    const void* __restrict__ b_res,
    const float* __restrict__ alpha_scales,
    const void* __restrict__ phi_rms_weight,
    const void* __restrict__ norm_weight,
    const void* __restrict__ signs_in,
    void* __restrict__ h_state_out,
    void* __restrict__ x_norm_out,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    float* __restrict__ gates_out,
    int n_branches,
    int hidden_size,
    int d_in,
    int padded_in,
    int n_groups,
    int state_dtype,
    int sub_dtype,
    int phi_dtype,
    int b_pre_dtype,
    int b_post_dtype,
    int b_res_dtype,
    int phi_rms_dtype,
    int norm_w_dtype,
    int sign_is_i8,
    float eps,
    float weight_offset,
    int sinkhorn_iters,
    float sinkhorn_eps,
    bool combine_after_update,
    bool use_sh_x) {
    extern __shared__ float sh_x[];
    __shared__ float sh_warp[HYPER_WARPS];
    __shared__ float sh_g_pre[HYPER_MAX_BRANCHES];
    __shared__ float sh_g_post[HYPER_MAX_BRANCHES];
    __shared__ float sh_m_res[HYPER_MAX_BRANCHES * HYPER_MAX_BRANCHES];

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t state_row_off = m * static_cast<int64_t>(n_branches) * hidden_size;
    const bool flat_mode = (d_in == n_branches * hidden_size);
    const float inv_n = 1.0f / static_cast<float>(n_branches);

    // Step 1: Global RMS over flattened [n, D] (or branch-mean [D])
    float sq_h = 0.0f;
    if (flat_mode) {
        for (int idx = tid; idx < d_in; idx += HYPER_THREADS) {
            const float v = hyper_load_f32(h_state, state_row_off + idx, state_dtype);
            sq_h = fmaf(v, v, sq_h);
        }
    } else {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            float acc = 0.0f;
            for (int n = 0; n < n_branches; ++n) {
                acc += hyper_load_f32(
                    h_state, state_row_off + static_cast<int64_t>(n) * hidden_size + d, state_dtype);
            }
            const float hbar = acc * inv_n;
            sq_h = fmaf(hbar, hbar, sq_h);
        }
    }
    const float tot_sq_h = block_sum_f32(sq_h, sh_warp, warp_id, lane);
    const float inv_rms_h = rsqrtf(tot_sq_h / static_cast<float>(d_in) + eps);

    // Step 2: Single fused projection Phi_all @ RMSNorm(H) -> raw pre/post/res logits
    const int n_gates = 2 * n_branches + n_branches * n_branches;
    const float a_pre = alpha_scales[0];
    const float a_post = alpha_scales[1];
    const float a_res = alpha_scales[2];

    for (int g = warp_id; g < n_gates; g += HYPER_WARPS) {
        const int64_t p_row = static_cast<int64_t>(g) * d_in;
        float dot = 0.0f;
        if (flat_mode) {
            for (int j = lane; j < d_in; j += 32) {
                float hv = hyper_load_f32(h_state, state_row_off + j, state_dtype);
                if (phi_rms_weight != nullptr) {
                    hv *= hyper_load_f32(phi_rms_weight, j, phi_rms_dtype);
                }
                dot = fmaf(hyper_load_f32(phi_all, p_row + j, phi_dtype), hv, dot);
            }
        } else {
            for (int d = lane; d < hidden_size; d += 32) {
                float acc = 0.0f;
                for (int n = 0; n < n_branches; ++n) {
                    acc += hyper_load_f32(
                        h_state, state_row_off + static_cast<int64_t>(n) * hidden_size + d, state_dtype);
                }
                float hbar = acc * inv_n;
                if (phi_rms_weight != nullptr) {
                    hbar *= hyper_load_f32(phi_rms_weight, d, phi_rms_dtype);
                }
                dot = fmaf(hyper_load_f32(phi_all, p_row + d, phi_dtype), hbar, dot);
            }
        }
        dot = warp_sum_f32(dot) * inv_rms_h;
        if (lane == 0) {
            if (g < n_branches) {
                const float b = hyper_load_f32(b_pre, g, b_pre_dtype);
                sh_g_pre[g] = hyper_sigmoid(fmaf(a_pre, dot, b));
            } else if (g < 2 * n_branches) {
                const int idx = g - n_branches;
                const float b = hyper_load_f32(b_post, idx, b_post_dtype);
                sh_g_post[idx] = 2.0f * hyper_sigmoid(fmaf(a_post, dot, b));
            } else {
                const int ij = g - 2 * n_branches;
                const float b = hyper_load_f32(b_res, ij, b_res_dtype);
                sh_m_res[ij] = fmaf(a_res, dot, b);
            }
        }
    }
    __syncthreads();

    // Step 3: Birkhoff polytope Sinkhorn-Knopp projection in SMEM
    if (tid == 0) {
        if (sinkhorn_iters > 0) {
            hyper_sinkhorn_inplace(sh_m_res, n_branches, sinkhorn_iters, sinkhorn_eps);
        } else {
            hyper_row_softmax_inplace(sh_m_res, n_branches);
        }
    }
    __syncthreads();

    if (gates_out != nullptr && tid < n_gates) {
        const int64_t g_off = m * static_cast<int64_t>(n_gates) + tid;
        if (tid < n_branches) {
            gates_out[g_off] = sh_g_pre[tid];
        } else if (tid < 2 * n_branches) {
            gates_out[g_off] = sh_g_post[tid - n_branches];
        } else {
            gates_out[g_off] = sh_m_res[tid - 2 * n_branches];
        }
    }

    // Step 4: Fused doubly-stochastic branch mix + post-inject + pre-combine + RMSNorm + FWHT-INT8
    hyper_branch_update_and_epilogue<N_BRANCH, SUBSPACE_DIM>(
        h_state, sublayer_out, h_state_out, x_norm_out,
        norm_weight, signs_in, x_i8_out, x_scales_out,
        sh_g_pre, sh_g_post, sh_m_res, sh_warp, sh_x,
        m, n_branches, hidden_size, padded_in, n_groups,
        state_dtype, sub_dtype, norm_w_dtype, sign_is_i8,
        eps, weight_offset, combine_after_update, use_sh_x,
        tid, warp_id, lane);
}

// ===========================================================================
// Kernel 4a: Inkling-2-Mini 6-layer Block Attention Residual
// ===========================================================================

template <int SUBSPACE_DIM>
__global__ __launch_bounds__(HYPER_THREADS, 2) void inkling_block_attn_res_kernel(
    const void* __restrict__ depth_hist,
    const void* __restrict__ q_proj,
    const void* __restrict__ key_norm_weight,
    const void* __restrict__ out_norm_weight,
    const void* __restrict__ signs_in,
    void* __restrict__ h_res_out,
    void* __restrict__ x_norm_out,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    float* __restrict__ attn_weights_out,
    int num_hist,
    int hidden_size,
    int padded_in,
    int n_groups,
    int hist_dtype,
    int q_dtype,
    int key_w_dtype,
    int out_w_dtype,
    int sign_is_i8,
    float attn_scale,
    float eps,
    float weight_offset,
    bool use_sh_x) {
    extern __shared__ float sh_x[];
    __shared__ float sh_warp[HYPER_WARPS];
    __shared__ float sh_attn_w[HYPER_MAX_HIST];

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t hist_row_off = m * static_cast<int64_t>(num_hist) * hidden_size;
    const int64_t d_row_off = m * static_cast<int64_t>(hidden_size);
    const int64_t pad_row_off = m * static_cast<int64_t>(padded_in);
    const int64_t grp_row_off = m * static_cast<int64_t>(n_groups);

    // Step 1: RMS-normalized depth key scores against pseudo-query q_proj
    for (int k = 0; k < num_hist; ++k) {
        const int64_t k_off = hist_row_off + static_cast<int64_t>(k) * hidden_size;
        float loc_sq = 0.0f;
        float loc_dot = 0.0f;
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float bv = hyper_load_f32(depth_hist, k_off + d, hist_dtype);
            const float qv = hyper_load_f32(q_proj, d, q_dtype);
            const float kw = (key_norm_weight != nullptr)
                ? (hyper_load_f32(key_norm_weight, d, key_w_dtype) + weight_offset)
                : 1.0f;
            loc_sq = nofma_add(loc_sq, nofma_mul(bv, bv));
            loc_dot = nofma_add(loc_dot, nofma_mul(qv, nofma_mul(bv, kw)));
        }
        const float tot_sq = block_sum_nofma_f32(loc_sq, sh_warp, warp_id, lane);
        const float tot_dot = block_sum_nofma_f32(loc_dot, sh_warp, warp_id, lane);
        if (tid == 0) {
            const float inv_rms_k = rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);
            sh_attn_w[k] = nofma_mul(attn_scale, nofma_mul(tot_dot, inv_rms_k));
        }
    }
    __syncthreads();

    if (tid == 0) {
        hyper_vec_softmax_inplace(sh_attn_w, num_hist);
    }
    __syncthreads();

    if (attn_weights_out != nullptr && tid < num_hist) {
        attn_weights_out[m * static_cast<int64_t>(num_hist) + tid] = sh_attn_w[tid];
    }

    // Step 2: Weighted depth aggregation h_res = sum_k w_k * depth_hist[k]
    const bool apply_out_norm = (out_norm_weight != nullptr);
    float loc_out_sq = 0.0f;
    for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
        float acc = 0.0f;
        for (int k = 0; k < num_hist; ++k) {
            const float bv = hyper_load_f32(
                depth_hist, hist_row_off + static_cast<int64_t>(k) * hidden_size + d, hist_dtype);
            acc = nofma_add(acc, nofma_mul(sh_attn_w[k], bv));
        }
        hyper_store_f32(h_res_out, d_row_off + d, acc, hist_dtype);
        if (use_sh_x) {
            sh_x[d] = acc;
        } else if (apply_out_norm || signs_in != nullptr) {
            hyper_store_f32(x_norm_out, d_row_off + d, acc, hist_dtype);
        }
        if (apply_out_norm) {
            loc_out_sq = nofma_add(loc_out_sq, nofma_mul(acc, acc));
        }
    }

    float inv_rms_out = 1.0f;
    if (apply_out_norm) {
        const float tot_out_sq = block_sum_nofma_f32(loc_out_sq, sh_warp, warp_id, lane);
        inv_rms_out = rsqrtf(tot_out_sq / static_cast<float>(hidden_size) + eps);
    } else if (signs_in == nullptr) {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float v = use_sh_x
                ? sh_x[d]
                : hyper_load_f32(h_res_out, d_row_off + d, hist_dtype);
            hyper_store_f32(x_norm_out, d_row_off + d, v, hist_dtype);
        }
        return;
    } else {
        __syncthreads();
    }

    if (!apply_out_norm && signs_in != nullptr) {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float v = use_sh_x
                ? sh_x[d]
                : hyper_load_f32(h_res_out, d_row_off + d, hist_dtype);
            hyper_store_f32(x_norm_out, d_row_off + d, v, hist_dtype);
        }
        __syncthreads();
    }

    hyper_epilogue_rmsnorm_fwht_i8<SUBSPACE_DIM>(
        sh_x, x_norm_out, d_row_off, hist_dtype,
        out_norm_weight, 0, out_w_dtype, apply_out_norm, inv_rms_out, weight_offset,
        signs_in, 0, sign_is_i8, x_i8_out, x_scales_out,
        pad_row_off, grp_row_off, hidden_size, n_groups,
        use_sh_x, tid, warp_id, lane);
}

// ===========================================================================
// Kernel 4b: Inkling-2-Mini Rank-64 Strict Non-FMA Cross-Pass Controllers
//   Optional fused Block Attention Residual input on passes 2 & 3.
//   Strict IEEE-754 non-FMA FP32 (__fmul_rn / __fadd_rn / __fsub_rn) throughout
//   down-proj, up-proj, and gated recurrence (1 - tanh(f)) * x + tanh(g) * m.
// ===========================================================================

template <int SUBSPACE_DIM>
__global__ __launch_bounds__(HYPER_THREADS, 2) void inkling_ctrl_kernel(
    const void* __restrict__ x_in,
    const void* __restrict__ m_in,
    const void* __restrict__ w_f_down,
    const void* __restrict__ w_f_up,
    const void* __restrict__ w_g_down,
    const void* __restrict__ w_g_up,
    const void* __restrict__ b_f_down,
    const void* __restrict__ b_f_up,
    const void* __restrict__ b_g_down,
    const void* __restrict__ b_g_up,
    const void* __restrict__ depth_hist,
    const void* __restrict__ q_proj,
    const void* __restrict__ key_norm_weight,
    const void* __restrict__ out_norm_weight,
    const void* __restrict__ signs_in,
    void* __restrict__ y_ctrl_out,
    void* __restrict__ x_norm_out,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    int num_ctrls,
    int rank_r,
    int hidden_size,
    int d_in,
    int num_hist,
    int padded_in,
    int n_groups,
    bool m_has_ctrl_dim,
    bool norm_has_ctrl_dim,
    bool signs_has_ctrl_dim,
    int x_dtype,
    int m_dtype,
    int wf_d_dtype,
    int wf_u_dtype,
    int wg_d_dtype,
    int wg_u_dtype,
    int bf_d_dtype,
    int bf_u_dtype,
    int bg_d_dtype,
    int bg_u_dtype,
    int hist_dtype,
    int q_dtype,
    int key_w_dtype,
    int out_w_dtype,
    int sign_is_i8,
    float attn_scale,
    float eps,
    float weight_offset,
    bool use_sh_x) {
    extern __shared__ float sh_dyn[];
    __shared__ float sh_warp[HYPER_WARPS];
    __shared__ float sh_attn_w[HYPER_MAX_HIST];

    const int r_aligned = ((rank_r + 3) / 4) * 4;
    float* sh_uf = sh_dyn;
    float* sh_ug = sh_dyn + r_aligned;
    float* sh_x = sh_dyn + 2 * r_aligned;

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int64_t c = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t d_row_off = m * static_cast<int64_t>(hidden_size);
    const int64_t mc_idx = m * static_cast<int64_t>(num_ctrls) + c;
    const int64_t mc_d_off = mc_idx * static_cast<int64_t>(hidden_size);
    const int64_t mc_pad_off = mc_idx * static_cast<int64_t>(padded_in);
    const int64_t mc_grp_off = mc_idx * static_cast<int64_t>(n_groups);
    const int64_t m_in_off = m_has_ctrl_dim ? mc_d_off : d_row_off;
    const int64_t hist_row_off = m * static_cast<int64_t>(num_hist) * hidden_size;
    const bool has_hist = (depth_hist != nullptr && num_hist > 0);
    const int out_dtype = has_hist ? hist_dtype : x_dtype;

    // Step 0: Load x_in or compute fused Block Attention Residual over depth_hist
    if (has_hist) {
        for (int k = 0; k < num_hist; ++k) {
            const int64_t k_off = hist_row_off + static_cast<int64_t>(k) * hidden_size;
            float loc_sq = 0.0f;
            float loc_dot = 0.0f;
            for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
                const float bv = hyper_load_f32(depth_hist, k_off + d, hist_dtype);
                const float qv = hyper_load_f32(q_proj, d, q_dtype);
                const float kw = (key_norm_weight != nullptr)
                    ? (hyper_load_f32(key_norm_weight, d, key_w_dtype) + weight_offset)
                    : 1.0f;
                loc_sq = nofma_add(loc_sq, nofma_mul(bv, bv));
                loc_dot = nofma_add(loc_dot, nofma_mul(qv, nofma_mul(bv, kw)));
            }
            const float tot_sq = block_sum_nofma_f32(loc_sq, sh_warp, warp_id, lane);
            const float tot_dot = block_sum_nofma_f32(loc_dot, sh_warp, warp_id, lane);
            if (tid == 0) {
                const float inv_rms_k = rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);
                sh_attn_w[k] = nofma_mul(attn_scale, nofma_mul(tot_dot, inv_rms_k));
            }
        }
        __syncthreads();
        if (tid == 0) {
            hyper_vec_softmax_inplace(sh_attn_w, num_hist);
        }
        __syncthreads();
        if (use_sh_x) {
            for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
                float acc = 0.0f;
                for (int k = 0; k < num_hist; ++k) {
                    const float bv = hyper_load_f32(
                        depth_hist, hist_row_off + static_cast<int64_t>(k) * hidden_size + d, hist_dtype);
                    acc = nofma_add(acc, nofma_mul(sh_attn_w[k], bv));
                }
                sh_x[d] = acc;
            }
            __syncthreads();
        }
    } else if (use_sh_x) {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            sh_x[d] = hyper_load_f32(x_in, d_row_off + d, x_dtype);
        }
        __syncthreads();
    }

    // Step 1: Rank-R down-projections u_f, u_g (strict IEEE-754 non-FMA FP32)
    const int64_t c_down_base = c * static_cast<int64_t>(rank_r) * d_in;
    const bool concat_xm = (d_in == 2 * hidden_size);

    for (int r = warp_id; r < rank_r; r += HYPER_WARPS) {
        const int64_t r_off = c_down_base + static_cast<int64_t>(r) * d_in;
        float acc_f = 0.0f;
        float acc_g = 0.0f;

        for (int d = lane; d < hidden_size; d += 32) {
            float xv = 0.0f;
            if (use_sh_x) {
                xv = sh_x[d];
            } else if (has_hist) {
                for (int k = 0; k < num_hist; ++k) {
                    const float bv = hyper_load_f32(
                        depth_hist, hist_row_off + static_cast<int64_t>(k) * hidden_size + d, hist_dtype);
                    xv = nofma_add(xv, nofma_mul(sh_attn_w[k], bv));
                }
            } else {
                xv = hyper_load_f32(x_in, d_row_off + d, x_dtype);
            }
            const float wfd = hyper_load_f32(w_f_down, r_off + d, wf_d_dtype);
            const float wgd = hyper_load_f32(w_g_down, r_off + d, wg_d_dtype);
            acc_f = nofma_add(acc_f, nofma_mul(wfd, xv));
            acc_g = nofma_add(acc_g, nofma_mul(wgd, xv));
        }

        if (concat_xm) {
            for (int d = lane; d < hidden_size; d += 32) {
                const float mv = hyper_load_f32(m_in, m_in_off + d, m_dtype);
                const float wfd = hyper_load_f32(w_f_down, r_off + hidden_size + d, wf_d_dtype);
                const float wgd = hyper_load_f32(w_g_down, r_off + hidden_size + d, wg_d_dtype);
                acc_f = nofma_add(acc_f, nofma_mul(wfd, mv));
                acc_g = nofma_add(acc_g, nofma_mul(wgd, mv));
            }
        }

        acc_f = warp_sum_nofma_f32(acc_f);
        acc_g = warp_sum_nofma_f32(acc_g);
        if (lane == 0) {
            if (b_f_down != nullptr) {
                acc_f = nofma_add(acc_f, hyper_load_f32(b_f_down, c * rank_r + r, bf_d_dtype));
            }
            if (b_g_down != nullptr) {
                acc_g = nofma_add(acc_g, hyper_load_f32(b_g_down, c * rank_r + r, bg_d_dtype));
            }
            sh_uf[r] = acc_f;
            sh_ug[r] = acc_g;
        }
    }
    __syncthreads();

    // Step 2: Coalesced up-projection + strict non-FMA (1 - tanh(f)) * x + tanh(g) * m
    const int64_t c_up_base = c * static_cast<int64_t>(rank_r) * hidden_size;
    const int64_t c_bias_base = c * static_cast<int64_t>(hidden_size);
    const bool apply_out_norm = (out_norm_weight != nullptr);
    float loc_out_sq = 0.0f;

    for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
        float fv = (b_f_up != nullptr)
            ? hyper_load_f32(b_f_up, c_bias_base + d, bf_u_dtype)
            : 0.0f;
        float gv = (b_g_up != nullptr)
            ? hyper_load_f32(b_g_up, c_bias_base + d, bg_u_dtype)
            : 0.0f;

        for (int r = 0; r < rank_r; ++r) {
            const int64_t ur_off = c_up_base + static_cast<int64_t>(r) * hidden_size + d;
            const float wfu = hyper_load_f32(w_f_up, ur_off, wf_u_dtype);
            const float wgu = hyper_load_f32(w_g_up, ur_off, wg_u_dtype);
            fv = nofma_add(fv, nofma_mul(wfu, sh_uf[r]));
            gv = nofma_add(gv, nofma_mul(wgu, sh_ug[r]));
        }

        float xv = 0.0f;
        if (use_sh_x) {
            xv = sh_x[d];
        } else if (has_hist) {
            for (int k = 0; k < num_hist; ++k) {
                const float bv = hyper_load_f32(
                    depth_hist, hist_row_off + static_cast<int64_t>(k) * hidden_size + d, hist_dtype);
                xv = nofma_add(xv, nofma_mul(sh_attn_w[k], bv));
            }
        } else {
            xv = hyper_load_f32(x_in, d_row_off + d, x_dtype);
        }
        const float mv = hyper_load_f32(m_in, m_in_off + d, m_dtype);

        const float tf = tanhf(fv);
        const float tg = tanhf(gv);
        const float one_minus_tf = nofma_sub(1.0f, tf);
        const float term_x = nofma_mul(one_minus_tf, xv);
        const float term_m = nofma_mul(tg, mv);
        const float yv = nofma_add(term_x, term_m);

        hyper_store_f32(y_ctrl_out, mc_d_off + d, yv, out_dtype);
        if (use_sh_x) {
            sh_x[d] = yv;
        } else if (apply_out_norm || signs_in != nullptr) {
            hyper_store_f32(x_norm_out, mc_d_off + d, yv, out_dtype);
        }
        if (apply_out_norm) {
            loc_out_sq = nofma_add(loc_out_sq, nofma_mul(yv, yv));
        }
    }

    float inv_rms_out = 1.0f;
    if (apply_out_norm) {
        const float tot_out_sq = block_sum_nofma_f32(loc_out_sq, sh_warp, warp_id, lane);
        inv_rms_out = rsqrtf(tot_out_sq / static_cast<float>(hidden_size) + eps);
    } else if (signs_in == nullptr) {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float yv = use_sh_x
                ? sh_x[d]
                : hyper_load_f32(y_ctrl_out, mc_d_off + d, out_dtype);
            hyper_store_f32(x_norm_out, mc_d_off + d, yv, out_dtype);
        }
        return;
    } else {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float yv = use_sh_x
                ? sh_x[d]
                : hyper_load_f32(y_ctrl_out, mc_d_off + d, out_dtype);
            hyper_store_f32(x_norm_out, mc_d_off + d, yv, out_dtype);
        }
        __syncthreads();
    }

    const int64_t norm_w_off = norm_has_ctrl_dim ? (c * static_cast<int64_t>(hidden_size)) : 0;
    const int64_t signs_off = signs_has_ctrl_dim ? (c * static_cast<int64_t>(padded_in)) : 0;

    hyper_epilogue_rmsnorm_fwht_i8<SUBSPACE_DIM>(
        sh_x, x_norm_out, mc_d_off, out_dtype,
        out_norm_weight, norm_w_off, out_w_dtype, apply_out_norm, inv_rms_out, weight_offset,
        signs_in, signs_off, sign_is_i8, x_i8_out, x_scales_out,
        mc_pad_off, mc_grp_off, hidden_size, n_groups,
        use_sh_x, tid, warp_id, lane);
}

// Multi-CTA split-grid Inkling controller kernels for low-batch regimes (M*C < 32).
// Splits rank-R down-projection across (R, M*C) CTAs and hidden-D up-projection across
// (ceil(D/32), M*C) CTAs so all SMs stream FP32 controller weights in parallel while
// preserving strict IEEE-754 non-FMA FP32 (__fmul_rn / __fadd_rn / __fsub_rn) parity.

__global__ __launch_bounds__(HYPER_THREADS, 2) void inkling_ctrl_hist_x_kernel(
    const void* __restrict__ depth_hist,
    const void* __restrict__ q_proj,
    const void* __restrict__ key_norm_weight,
    float* __restrict__ x_eff_out,
    int hidden_size,
    int num_hist,
    int hist_dtype,
    int q_dtype,
    int key_w_dtype,
    float attn_scale,
    float eps,
    float weight_offset) {
    __shared__ float sh_warp[HYPER_WARPS];
    __shared__ float sh_attn_w[HYPER_MAX_HIST];

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t hist_row_off = m * static_cast<int64_t>(num_hist) * hidden_size;
    const int64_t d_row_off = m * static_cast<int64_t>(hidden_size);

    for (int k = 0; k < num_hist; ++k) {
        const int64_t k_off = hist_row_off + static_cast<int64_t>(k) * hidden_size;
        float loc_sq = 0.0f;
        float loc_dot = 0.0f;
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float bv = hyper_load_f32(depth_hist, k_off + d, hist_dtype);
            const float qv = hyper_load_f32(q_proj, d, q_dtype);
            const float kw = (key_norm_weight != nullptr)
                ? (hyper_load_f32(key_norm_weight, d, key_w_dtype) + weight_offset)
                : 1.0f;
            loc_sq = nofma_add(loc_sq, nofma_mul(bv, bv));
            loc_dot = nofma_add(loc_dot, nofma_mul(qv, nofma_mul(bv, kw)));
        }
        const float tot_sq = block_sum_nofma_f32(loc_sq, sh_warp, warp_id, lane);
        const float tot_dot = block_sum_nofma_f32(loc_dot, sh_warp, warp_id, lane);
        if (tid == 0) {
            const float inv_rms_k = rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);
            sh_attn_w[k] = nofma_mul(attn_scale, nofma_mul(tot_dot, inv_rms_k));
        }
    }
    __syncthreads();
    if (tid == 0) {
        hyper_vec_softmax_inplace(sh_attn_w, num_hist);
    }
    __syncthreads();

    for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
        float acc = 0.0f;
        for (int k = 0; k < num_hist; ++k) {
            const float bv = hyper_load_f32(
                depth_hist, hist_row_off + static_cast<int64_t>(k) * hidden_size + d, hist_dtype);
            acc = nofma_add(acc, nofma_mul(sh_attn_w[k], bv));
        }
        x_eff_out[d_row_off + d] = acc;
    }
}

__global__ __launch_bounds__(HYPER_THREADS, 4) void inkling_ctrl_down_split_kernel(
    const void* __restrict__ x_src,
    const void* __restrict__ m_in,
    const void* __restrict__ w_f_down,
    const void* __restrict__ w_g_down,
    const void* __restrict__ b_f_down,
    const void* __restrict__ b_g_down,
    float* __restrict__ uf_out,
    float* __restrict__ ug_out,
    int num_ctrls,
    int rank_r,
    int hidden_size,
    int d_in,
    bool m_has_ctrl_dim,
    int x_src_dtype,
    int m_dtype,
    int wf_d_dtype,
    int wg_d_dtype,
    int bf_d_dtype,
    int bg_d_dtype) {
    __shared__ float sh_warp[HYPER_WARPS];

    const int r = static_cast<int>(blockIdx.x);
    const int64_t mc_idx = static_cast<int64_t>(blockIdx.y);
    const int64_t m = mc_idx / num_ctrls;
    const int64_t c = mc_idx - m * num_ctrls;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t d_row_off = m * static_cast<int64_t>(hidden_size);
    const int64_t mc_d_off = mc_idx * static_cast<int64_t>(hidden_size);
    const int64_t m_in_off = m_has_ctrl_dim ? mc_d_off : d_row_off;
    const int64_t r_off =
        (c * static_cast<int64_t>(rank_r) + static_cast<int64_t>(r)) * static_cast<int64_t>(d_in);
    const bool concat_xm = (d_in == 2 * hidden_size);

    float acc_f = 0.0f;
    float acc_g = 0.0f;

    for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
        const float xv = hyper_load_f32(x_src, d_row_off + d, x_src_dtype);
        const float wfd = hyper_load_f32(w_f_down, r_off + d, wf_d_dtype);
        const float wgd = hyper_load_f32(w_g_down, r_off + d, wg_d_dtype);
        acc_f = nofma_add(acc_f, nofma_mul(wfd, xv));
        acc_g = nofma_add(acc_g, nofma_mul(wgd, xv));
    }

    if (concat_xm) {
        for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
            const float mv = hyper_load_f32(m_in, m_in_off + d, m_dtype);
            const float wfd = hyper_load_f32(w_f_down, r_off + hidden_size + d, wf_d_dtype);
            const float wgd = hyper_load_f32(w_g_down, r_off + hidden_size + d, wg_d_dtype);
            acc_f = nofma_add(acc_f, nofma_mul(wfd, mv));
            acc_g = nofma_add(acc_g, nofma_mul(wgd, mv));
        }
    }

    const float tot_f = block_sum_nofma_f32(acc_f, sh_warp, warp_id, lane);
    const float tot_g = block_sum_nofma_f32(acc_g, sh_warp, warp_id, lane);
    if (tid == 0) {
        float vf = tot_f;
        float vg = tot_g;
        if (b_f_down != nullptr) {
            vf = nofma_add(vf, hyper_load_f32(b_f_down, c * rank_r + r, bf_d_dtype));
        }
        if (b_g_down != nullptr) {
            vg = nofma_add(vg, hyper_load_f32(b_g_down, c * rank_r + r, bg_d_dtype));
        }
        const int64_t out_idx = mc_idx * static_cast<int64_t>(rank_r) + r;
        uf_out[out_idx] = vf;
        ug_out[out_idx] = vg;
    }
}

__global__ __launch_bounds__(128, 4) void inkling_ctrl_up_split_kernel(
    const void* __restrict__ x_src,
    const void* __restrict__ m_in,
    const float* __restrict__ uf_in,
    const float* __restrict__ ug_in,
    const void* __restrict__ w_f_up,
    const void* __restrict__ w_g_up,
    const void* __restrict__ b_f_up,
    const void* __restrict__ b_g_up,
    void* __restrict__ y_ctrl_out,
    void* __restrict__ x_norm_out,
    int num_ctrls,
    int rank_r,
    int hidden_size,
    bool m_has_ctrl_dim,
    bool write_x_norm_directly,
    int x_src_dtype,
    int m_dtype,
    int wf_u_dtype,
    int wg_u_dtype,
    int bf_u_dtype,
    int bg_u_dtype,
    int out_dtype) {
    extern __shared__ float sh_dyn[];
    __shared__ float sh_pf[4][32];
    __shared__ float sh_pg[4][32];

    const int r_aligned = ((rank_r + 3) / 4) * 4;
    float* sh_uf = sh_dyn;
    float* sh_ug = sh_dyn + r_aligned;

    const int64_t mc_idx = static_cast<int64_t>(blockIdx.y);
    const int64_t m = mc_idx / num_ctrls;
    const int64_t c = mc_idx - m * num_ctrls;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d = static_cast<int>(blockIdx.x) * 32 + lane;

    const int64_t u_base = mc_idx * static_cast<int64_t>(rank_r);
    for (int r = tid; r < rank_r; r += 128) {
        sh_uf[r] = uf_in[u_base + r];
        sh_ug[r] = ug_in[u_base + r];
    }
    __syncthreads();

    float pf = 0.0f;
    float pg = 0.0f;
    if (d < hidden_size) {
        const int64_t c_up_base = c * static_cast<int64_t>(rank_r) * hidden_size;
        for (int r = warp_id; r < rank_r; r += 4) {
            const int64_t ur_off = c_up_base + static_cast<int64_t>(r) * hidden_size + d;
            const float wfu = hyper_load_f32(w_f_up, ur_off, wf_u_dtype);
            const float wgu = hyper_load_f32(w_g_up, ur_off, wg_u_dtype);
            pf = nofma_add(pf, nofma_mul(wfu, sh_uf[r]));
            pg = nofma_add(pg, nofma_mul(wgu, sh_ug[r]));
        }
    }
    sh_pf[warp_id][lane] = pf;
    sh_pg[warp_id][lane] = pg;
    __syncthreads();

    if (warp_id == 0 && d < hidden_size) {
        const int64_t c_bias_base = c * static_cast<int64_t>(hidden_size);
        float fv = (b_f_up != nullptr)
            ? hyper_load_f32(b_f_up, c_bias_base + d, bf_u_dtype)
            : 0.0f;
        float gv = (b_g_up != nullptr)
            ? hyper_load_f32(b_g_up, c_bias_base + d, bg_u_dtype)
            : 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            fv = nofma_add(fv, sh_pf[w][lane]);
            gv = nofma_add(gv, sh_pg[w][lane]);
        }

        const int64_t d_row_off = m * static_cast<int64_t>(hidden_size);
        const int64_t mc_d_off = mc_idx * static_cast<int64_t>(hidden_size);
        const int64_t m_in_off = m_has_ctrl_dim ? mc_d_off : d_row_off;
        const float xv = hyper_load_f32(x_src, d_row_off + d, x_src_dtype);
        const float mv = hyper_load_f32(m_in, m_in_off + d, m_dtype);

        const float tf = tanhf(fv);
        const float tg = tanhf(gv);
        const float one_minus_tf = nofma_sub(1.0f, tf);
        const float term_x = nofma_mul(one_minus_tf, xv);
        const float term_m = nofma_mul(tg, mv);
        const float yv = nofma_add(term_x, term_m);

        hyper_store_f32(y_ctrl_out, mc_d_off + d, yv, out_dtype);
        if (write_x_norm_directly) {
            hyper_store_f32(x_norm_out, mc_d_off + d, yv, out_dtype);
        }
    }
}

template <int SUBSPACE_DIM>
__global__ __launch_bounds__(HYPER_THREADS, 2) void inkling_ctrl_epilogue_kernel(
    const void* __restrict__ y_ctrl_in,
    const void* __restrict__ out_norm_weight,
    const void* __restrict__ signs_in,
    void* __restrict__ x_norm_out,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scales_out,
    int num_ctrls,
    int hidden_size,
    int padded_in,
    int n_groups,
    bool norm_has_ctrl_dim,
    bool signs_has_ctrl_dim,
    int out_dtype,
    int out_w_dtype,
    int sign_is_i8,
    float eps,
    float weight_offset,
    bool use_sh_x) {
    extern __shared__ float sh_x[];
    __shared__ float sh_warp[HYPER_WARPS];

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const int64_t c = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t mc_idx = m * static_cast<int64_t>(num_ctrls) + c;
    const int64_t mc_d_off = mc_idx * static_cast<int64_t>(hidden_size);
    const int64_t mc_pad_off = mc_idx * static_cast<int64_t>(padded_in);
    const int64_t mc_grp_off = mc_idx * static_cast<int64_t>(n_groups);
    const bool apply_out_norm = (out_norm_weight != nullptr);

    float loc_out_sq = 0.0f;
    for (int d = tid; d < hidden_size; d += HYPER_THREADS) {
        const float yv = hyper_load_f32(y_ctrl_in, mc_d_off + d, out_dtype);
        if (use_sh_x) {
            sh_x[d] = yv;
        }
        if (!apply_out_norm || !use_sh_x) {
            hyper_store_f32(x_norm_out, mc_d_off + d, yv, out_dtype);
        }
        if (apply_out_norm) {
            loc_out_sq = nofma_add(loc_out_sq, nofma_mul(yv, yv));
        }
    }
    __syncthreads();

    float inv_rms_out = 1.0f;
    if (apply_out_norm) {
        const float tot_out_sq = block_sum_nofma_f32(loc_out_sq, sh_warp, warp_id, lane);
        inv_rms_out = rsqrtf(tot_out_sq / static_cast<float>(hidden_size) + eps);
    }

    const int64_t norm_w_off = norm_has_ctrl_dim ? (c * static_cast<int64_t>(hidden_size)) : 0;
    const int64_t signs_off = signs_has_ctrl_dim ? (c * static_cast<int64_t>(padded_in)) : 0;

    hyper_epilogue_rmsnorm_fwht_i8<SUBSPACE_DIM>(
        sh_x, x_norm_out, mc_d_off, out_dtype,
        out_norm_weight, norm_w_off, out_w_dtype, apply_out_norm, inv_rms_out, weight_offset,
        signs_in, signs_off, sign_is_i8, x_i8_out, x_scales_out,
        mc_pad_off, mc_grp_off, hidden_size, n_groups,
        use_sh_x, tid, warp_id, lane);
}

// ---------------------------------------------------------------------------
// Output tensor allocation / validation helpers (zero allocation when pre-alloc)
// ---------------------------------------------------------------------------

static inline torch::Tensor resolve_out_tensor(
    const c10::optional<torch::Tensor>& opt,
    const std::vector<int64_t>& expected_sizes,
    const torch::TensorOptions& opts,
    const char* name) {
    if (opt.has_value() && opt.value().defined() && opt.value().numel() > 0) {
        auto t = opt.value();
        TORCH_CHECK(t.is_cuda() && t.is_contiguous(),
                    name, " must be a contiguous CUDA tensor");
        TORCH_CHECK(t.scalar_type() == opts.dtype(),
                    name, " dtype mismatch");
        TORCH_CHECK(t.sizes().vec() == expected_sizes,
                    name, " shape mismatch");
        return t;
    }
    return torch::empty(expected_sizes, opts);
}

static inline void check_fwht_args(
    const c10::optional<torch::Tensor>& signs_in_opt,
    int64_t hidden_size,
    int64_t& padded_in,
    int64_t subspace_dim,
    bool& has_signs,
    torch::Tensor& signs_c,
    int& sign_is_i8,
    int64_t& n_groups,
    int64_t expected_leading = 1) {
    has_signs = (signs_in_opt.has_value() && signs_in_opt.value().defined() && signs_in_opt.value().numel() > 0);
    if (!has_signs) {
        padded_in = 0;
        n_groups = 0;
        sign_is_i8 = 1;
        return;
    }
    signs_c = signs_in_opt.value().contiguous();
    TORCH_CHECK(signs_c.is_cuda(), "signs_in must be a CUDA tensor");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    if (signs_c.scalar_type() == torch::kChar) {
        sign_is_i8 = 1;
    } else if (signs_c.scalar_type() == torch::kFloat32) {
        sign_is_i8 = 0;
    } else {
        TORCH_CHECK(false, "signs_in must be int8 or float32");
    }
    const int64_t inferred_pad = (signs_c.dim() == 2) ? signs_c.size(1) : signs_c.numel();
    if (padded_in <= 0) {
        padded_in = inferred_pad;
    }
    TORCH_CHECK(inferred_pad == padded_in, "signs_in last dimension must match padded_in");
    if (signs_c.dim() == 2) {
        TORCH_CHECK(signs_c.size(0) == expected_leading,
                    "2D signs_in leading dim must match controller count");
    }
    TORCH_CHECK(padded_in >= hidden_size, "padded_in must be >= hidden_size");
    TORCH_CHECK(padded_in % subspace_dim == 0, "padded_in must be divisible by subspace_dim");
    n_groups = padded_in / subspace_dim;
}

}  // namespace

// ===========================================================================
// Host entrypoints
// ===========================================================================

std::vector<torch::Tensor> mate_cuda_hyper_gr4(
    torch::Tensor h_state,
    c10::optional<torch::Tensor> sublayer_out,
    torch::Tensor w_down,
    torch::Tensor w_up,
    torch::Tensor b_pre,
    torch::Tensor b_post,
    torch::Tensor b_res,
    torch::Tensor alpha_scales,
    torch::Tensor norm_weight,
    c10::optional<torch::Tensor> signs_in,
    double eps,
    double weight_offset,
    int64_t padded_in,
    int64_t subspace_dim,
    int64_t gate_act,
    bool combine_after_update,
    c10::optional<torch::Tensor> h_state_out_opt,
    c10::optional<torch::Tensor> x_norm_out_opt,
    c10::optional<torch::Tensor> x_i8_out_opt,
    c10::optional<torch::Tensor> x_scales_out_opt,
    c10::optional<torch::Tensor> gates_out_opt) {
    TORCH_CHECK(h_state.is_cuda() && w_down.is_cuda() && w_up.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(b_pre.is_cuda() && b_post.is_cuda() && b_res.is_cuda(), "biases must be CUDA");
    TORCH_CHECK(alpha_scales.is_cuda() && norm_weight.is_cuda(), "scales/norm_weight must be CUDA");
    TORCH_CHECK(h_state.dim() == 3, "h_state must be 3D [M, N, D]");

    const int64_t batch_m = h_state.size(0);
    const int64_t n_branches = h_state.size(1);
    const int64_t hidden_size = h_state.size(2);
    TORCH_CHECK(n_branches >= 1 && n_branches <= HYPER_MAX_BRANCHES,
                "n_branches must be in [1, 8]");
    TORCH_CHECK(hidden_size > 0, "hidden_size must be positive");

    const int64_t rank_r = w_down.size(0);
    const int64_t d_in = w_down.size(1);
    const int64_t n_gates = 2 * n_branches + n_branches * n_branches;
    TORCH_CHECK(w_down.dim() == 2 && (d_in == hidden_size || d_in == n_branches * hidden_size),
                "w_down must have shape [r, D] or [r, N*D]");
    TORCH_CHECK(w_up.dim() == 2 && w_up.size(0) == n_gates && w_up.size(1) == rank_r,
                "w_up must have shape [2*N + N*N, r]");
    TORCH_CHECK(b_pre.numel() == n_branches && b_post.numel() == n_branches &&
                b_res.numel() == n_branches * n_branches,
                "bias shapes must match n_branches");
    TORCH_CHECK(alpha_scales.numel() == 3, "alpha_scales must have 3 elements");
    TORCH_CHECK(norm_weight.numel() == hidden_size, "norm_weight length must match D");

    c10::cuda::CUDAGuard device_guard(h_state.device());
    auto h_c = h_state.contiguous();
    auto wd_c = w_down.contiguous();
    auto wu_c = w_up.contiguous();
    auto bp_c = b_pre.contiguous();
    auto bo_c = b_post.contiguous();
    auto br_c = b_res.contiguous();
    auto alpha_c = alpha_scales.to(torch::kFloat32).contiguous();
    auto nw_c = norm_weight.contiguous();

    torch::Tensor sub_c;
    const void* sub_ptr = nullptr;
    int sub_dtype = 0;
    if (sublayer_out.has_value() && sublayer_out.value().defined() && sublayer_out.value().numel() > 0) {
        sub_c = sublayer_out.value().contiguous();
        TORCH_CHECK(sub_c.is_cuda() && sub_c.dim() == 2 &&
                    sub_c.size(0) == batch_m && sub_c.size(1) == hidden_size,
                    "sublayer_out must be CUDA [M, D]");
        sub_ptr = sub_c.data_ptr();
        sub_dtype = hyper_dtype_to_code(sub_c.scalar_type());
    }

    bool has_signs = false;
    torch::Tensor signs_c;
    int sign_is_i8 = 1;
    int64_t n_groups = 0;
    check_fwht_args(signs_in, hidden_size, padded_in, subspace_dim,
                    has_signs, signs_c, sign_is_i8, n_groups);

    auto h_out = resolve_out_tensor(
        h_state_out_opt, {batch_m, n_branches, hidden_size}, h_c.options(), "h_state_out");
    auto x_norm = resolve_out_tensor(
        x_norm_out_opt, {batch_m, hidden_size}, h_c.options(), "x_norm_out");
    torch::Tensor x_i8;
    torch::Tensor x_sc;
    if (has_signs) {
        x_i8 = resolve_out_tensor(
            x_i8_out_opt, {batch_m, padded_in}, h_c.options().dtype(torch::kChar), "x_i8_out");
        x_sc = resolve_out_tensor(
            x_scales_out_opt, {batch_m, n_groups}, h_c.options().dtype(torch::kFloat32), "x_scales_out");
    } else {
        x_i8 = torch::empty({0}, h_c.options().dtype(torch::kChar));
        x_sc = torch::empty({0}, h_c.options().dtype(torch::kFloat32));
    }

    float* gates_ptr = nullptr;
    torch::Tensor gates_t;
    if (gates_out_opt.has_value() && gates_out_opt.value().defined() && gates_out_opt.value().numel() > 0) {
        gates_t = resolve_out_tensor(
            gates_out_opt, {batch_m, n_gates}, h_c.options().dtype(torch::kFloat32), "gates_out");
        gates_ptr = gates_t.data_ptr<float>();
    }

    if (batch_m == 0) {
        return {h_out, x_norm, x_i8, x_sc};
    }

    const int r_aligned = static_cast<int>(((rank_r + 3) / 4) * 4);
    const bool use_sh_x = (r_aligned + hidden_size) <= HYPER_MAX_SH_FLOATS;
    const size_t smem_bytes = static_cast<size_t>(
        r_aligned + (use_sh_x ? hidden_size : 0)) * sizeof(float);
    TORCH_CHECK(smem_bytes <= static_cast<size_t>(HYPER_MAX_SH_FLOATS) * sizeof(float),
                "rank_r exceeds single-CTA shared memory budget");

    const int state_dtype = hyper_dtype_to_code(h_c.scalar_type());
    const int wd_dtype = hyper_dtype_to_code(wd_c.scalar_type());
    const int wu_dtype = hyper_dtype_to_code(wu_c.scalar_type());
    const int bp_dtype = hyper_dtype_to_code(bp_c.scalar_type());
    const int bo_dtype = hyper_dtype_to_code(bo_c.scalar_type());
    const int br_dtype = hyper_dtype_to_code(br_c.scalar_type());
    const int nw_dtype = hyper_dtype_to_code(nw_c.scalar_type());
    const void* signs_ptr = has_signs ? signs_c.data_ptr() : nullptr;
    int8_t* x_i8_ptr = has_signs ? x_i8.data_ptr<int8_t>() : nullptr;
    float* x_sc_ptr = has_signs ? x_sc.data_ptr<float>() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(static_cast<unsigned int>(batch_m));
    const dim3 block(HYPER_THREADS);

    if (n_branches == 4) {
        if (has_signs && subspace_dim == 64) {
            hyper_gr4_kernel<4, 64><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, wd_c.data_ptr(), wu_c.data_ptr(),
                bp_c.data_ptr(), bo_c.data_ptr(), br_c.data_ptr(),
                alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(rank_r), static_cast<int>(d_in),
                static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, wd_dtype, wu_dtype,
                bp_dtype, bo_dtype, br_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(gate_act), combine_after_update, use_sh_x);
        } else {
            hyper_gr4_kernel<4, 128><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, wd_c.data_ptr(), wu_c.data_ptr(),
                bp_c.data_ptr(), bo_c.data_ptr(), br_c.data_ptr(),
                alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(rank_r), static_cast<int>(d_in),
                static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, wd_dtype, wu_dtype,
                bp_dtype, bo_dtype, br_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(gate_act), combine_after_update, use_sh_x);
        }
    } else {
        if (has_signs && subspace_dim == 64) {
            hyper_gr4_kernel<0, 64><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, wd_c.data_ptr(), wu_c.data_ptr(),
                bp_c.data_ptr(), bo_c.data_ptr(), br_c.data_ptr(),
                alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(rank_r), static_cast<int>(d_in),
                static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, wd_dtype, wu_dtype,
                bp_dtype, bo_dtype, br_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(gate_act), combine_after_update, use_sh_x);
        } else {
            hyper_gr4_kernel<0, 128><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, wd_c.data_ptr(), wu_c.data_ptr(),
                bp_c.data_ptr(), bo_c.data_ptr(), br_c.data_ptr(),
                alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(rank_r), static_cast<int>(d_in),
                static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, wd_dtype, wu_dtype,
                bp_dtype, bo_dtype, br_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(gate_act), combine_after_update, use_sh_x);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h_out, x_norm, x_i8, x_sc};
}

std::vector<torch::Tensor> mate_cuda_hyper_ihc4(
    torch::Tensor h_state,
    c10::optional<torch::Tensor> sublayer_out,
    torch::Tensor phi_width,
    torch::Tensor phi_pre,
    torch::Tensor phi_post,
    torch::Tensor b_width,
    torch::Tensor b_pre,
    torch::Tensor b_post,
    torch::Tensor alpha_scales,
    torch::Tensor norm_weight,
    c10::optional<torch::Tensor> signs_in,
    double eps,
    double weight_offset,
    int64_t sinkhorn_iters,
    double sinkhorn_eps,
    bool convex_pre,
    int64_t padded_in,
    int64_t subspace_dim,
    bool combine_after_update,
    c10::optional<torch::Tensor> h_state_out_opt,
    c10::optional<torch::Tensor> x_norm_out_opt,
    c10::optional<torch::Tensor> x_i8_out_opt,
    c10::optional<torch::Tensor> x_scales_out_opt,
    c10::optional<torch::Tensor> gates_out_opt) {
    TORCH_CHECK(h_state.is_cuda() && phi_width.is_cuda() && phi_pre.is_cuda() && phi_post.is_cuda(),
                "inputs must be CUDA");
    TORCH_CHECK(b_width.is_cuda() && b_pre.is_cuda() && b_post.is_cuda(), "biases must be CUDA");
    TORCH_CHECK(alpha_scales.is_cuda() && norm_weight.is_cuda(), "scales/norm_weight must be CUDA");
    TORCH_CHECK(h_state.dim() == 3, "h_state must be 3D [M, N, D]");

    const int64_t batch_m = h_state.size(0);
    const int64_t n_branches = h_state.size(1);
    const int64_t hidden_size = h_state.size(2);
    const int64_t n_gates = 2 * n_branches + n_branches * n_branches;
    TORCH_CHECK(n_branches >= 1 && n_branches <= HYPER_MAX_BRANCHES,
                "n_branches must be in [1, 8]");
    TORCH_CHECK(phi_width.dim() == 2 && phi_width.size(0) == hidden_size &&
                phi_width.size(1) == n_branches, "phi_width must be [D, N]");
    TORCH_CHECK(phi_pre.numel() == hidden_size && phi_post.numel() == hidden_size,
                "phi_pre/phi_post length must match D");
    TORCH_CHECK(b_width.numel() == n_branches * n_branches &&
                b_pre.numel() == n_branches && b_post.numel() == n_branches,
                "bias shapes must match n_branches");
    TORCH_CHECK(alpha_scales.numel() == 3, "alpha_scales must have 3 elements");
    TORCH_CHECK(norm_weight.numel() == hidden_size, "norm_weight length must match D");

    c10::cuda::CUDAGuard device_guard(h_state.device());
    auto h_c = h_state.contiguous();
    auto pw_c = phi_width.contiguous();
    auto pp_c = phi_pre.contiguous();
    auto po_c = phi_post.contiguous();
    auto bw_c = b_width.contiguous();
    auto bp_c = b_pre.contiguous();
    auto bo_c = b_post.contiguous();
    auto alpha_c = alpha_scales.to(torch::kFloat32).contiguous();
    auto nw_c = norm_weight.contiguous();

    torch::Tensor sub_c;
    const void* sub_ptr = nullptr;
    int sub_dtype = 0;
    if (sublayer_out.has_value() && sublayer_out.value().defined() && sublayer_out.value().numel() > 0) {
        sub_c = sublayer_out.value().contiguous();
        TORCH_CHECK(sub_c.is_cuda() && sub_c.dim() == 2 &&
                    sub_c.size(0) == batch_m && sub_c.size(1) == hidden_size,
                    "sublayer_out must be CUDA [M, D]");
        sub_ptr = sub_c.data_ptr();
        sub_dtype = hyper_dtype_to_code(sub_c.scalar_type());
    }

    bool has_signs = false;
    torch::Tensor signs_c;
    int sign_is_i8 = 1;
    int64_t n_groups = 0;
    check_fwht_args(signs_in, hidden_size, padded_in, subspace_dim,
                    has_signs, signs_c, sign_is_i8, n_groups);

    auto h_out = resolve_out_tensor(
        h_state_out_opt, {batch_m, n_branches, hidden_size}, h_c.options(), "h_state_out");
    auto x_norm = resolve_out_tensor(
        x_norm_out_opt, {batch_m, hidden_size}, h_c.options(), "x_norm_out");
    torch::Tensor x_i8;
    torch::Tensor x_sc;
    if (has_signs) {
        x_i8 = resolve_out_tensor(
            x_i8_out_opt, {batch_m, padded_in}, h_c.options().dtype(torch::kChar), "x_i8_out");
        x_sc = resolve_out_tensor(
            x_scales_out_opt, {batch_m, n_groups}, h_c.options().dtype(torch::kFloat32), "x_scales_out");
    } else {
        x_i8 = torch::empty({0}, h_c.options().dtype(torch::kChar));
        x_sc = torch::empty({0}, h_c.options().dtype(torch::kFloat32));
    }

    float* gates_ptr = nullptr;
    torch::Tensor gates_t;
    if (gates_out_opt.has_value() && gates_out_opt.value().defined() && gates_out_opt.value().numel() > 0) {
        gates_t = resolve_out_tensor(
            gates_out_opt, {batch_m, n_gates}, h_c.options().dtype(torch::kFloat32), "gates_out");
        gates_ptr = gates_t.data_ptr<float>();
    }

    if (batch_m == 0) {
        return {h_out, x_norm, x_i8, x_sc};
    }

    const bool use_sh_x = hidden_size <= HYPER_MAX_SH_FLOATS;
    const size_t smem_bytes = use_sh_x ? static_cast<size_t>(hidden_size) * sizeof(float) : 0u;

    const int state_dtype = hyper_dtype_to_code(h_c.scalar_type());
    const int pw_dtype = hyper_dtype_to_code(pw_c.scalar_type());
    const int pp_dtype = hyper_dtype_to_code(pp_c.scalar_type());
    const int po_dtype = hyper_dtype_to_code(po_c.scalar_type());
    const int bw_dtype = hyper_dtype_to_code(bw_c.scalar_type());
    const int bp_dtype = hyper_dtype_to_code(bp_c.scalar_type());
    const int bo_dtype = hyper_dtype_to_code(bo_c.scalar_type());
    const int nw_dtype = hyper_dtype_to_code(nw_c.scalar_type());
    const void* signs_ptr = has_signs ? signs_c.data_ptr() : nullptr;
    int8_t* x_i8_ptr = has_signs ? x_i8.data_ptr<int8_t>() : nullptr;
    float* x_sc_ptr = has_signs ? x_sc.data_ptr<float>() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(static_cast<unsigned int>(batch_m));
    const dim3 block(HYPER_THREADS);

    if (n_branches == 4) {
        if (batch_m <= 8 && hidden_size >= 512) {
            const int raw_blocks = static_cast<int>((hidden_size + HYPER_THREADS - 1) / HYPER_THREADS);
            const int c_blocks = (raw_blocks < 16) ? raw_blocks : 16;
            torch::Tensor partials = torch::empty(
                {batch_m, c_blocks, 28}, h_c.options().dtype(torch::kFloat32));
            const dim3 r_grid(
                static_cast<unsigned int>(c_blocks),
                static_cast<unsigned int>(batch_m));
            hyper_ihc4_reduce4_kernel<<<r_grid, block, 0, stream>>>(
                h_c.data_ptr(), pw_c.data_ptr(), pp_c.data_ptr(), po_c.data_ptr(),
                partials.data_ptr<float>(),
                static_cast<int>(hidden_size),
                state_dtype, pw_dtype, pp_dtype, po_dtype);
            if (has_signs && subspace_dim == 64) {
                hyper_ihc4_apply4_kernel<64><<<grid, block, smem_bytes, stream>>>(
                    h_c.data_ptr(), sub_ptr, partials.data_ptr<float>(),
                    bw_c.data_ptr(), bp_c.data_ptr(), bo_c.data_ptr(),
                    alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                    h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                    c_blocks, static_cast<int>(hidden_size),
                    static_cast<int>(padded_in), static_cast<int>(n_groups),
                    state_dtype, sub_dtype, bw_dtype, bp_dtype, bo_dtype, nw_dtype,
                    sign_is_i8, static_cast<float>(eps), static_cast<float>(weight_offset),
                    static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                    convex_pre, combine_after_update, use_sh_x);
            } else {
                hyper_ihc4_apply4_kernel<128><<<grid, block, smem_bytes, stream>>>(
                    h_c.data_ptr(), sub_ptr, partials.data_ptr<float>(),
                    bw_c.data_ptr(), bp_c.data_ptr(), bo_c.data_ptr(),
                    alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                    h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                    c_blocks, static_cast<int>(hidden_size),
                    static_cast<int>(padded_in), static_cast<int>(n_groups),
                    state_dtype, sub_dtype, bw_dtype, bp_dtype, bo_dtype, nw_dtype,
                    sign_is_i8, static_cast<float>(eps), static_cast<float>(weight_offset),
                    static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                    convex_pre, combine_after_update, use_sh_x);
            }
        } else if (has_signs && subspace_dim == 64) {
            hyper_ihc4_kernel<4, 64><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, pw_c.data_ptr(), pp_c.data_ptr(), po_c.data_ptr(),
                bw_c.data_ptr(), bp_c.data_ptr(), bo_c.data_ptr(),
                alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, pw_dtype, pp_dtype, po_dtype,
                bw_dtype, bp_dtype, bo_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                convex_pre, combine_after_update, use_sh_x);
        } else {
            hyper_ihc4_kernel<4, 128><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, pw_c.data_ptr(), pp_c.data_ptr(), po_c.data_ptr(),
                bw_c.data_ptr(), bp_c.data_ptr(), bo_c.data_ptr(),
                alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, pw_dtype, pp_dtype, po_dtype,
                bw_dtype, bp_dtype, bo_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                convex_pre, combine_after_update, use_sh_x);
        }
    } else {
        if (has_signs && subspace_dim == 64) {
            hyper_ihc4_kernel<0, 64><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, pw_c.data_ptr(), pp_c.data_ptr(), po_c.data_ptr(),
                bw_c.data_ptr(), bp_c.data_ptr(), bo_c.data_ptr(),
                alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, pw_dtype, pp_dtype, po_dtype,
                bw_dtype, bp_dtype, bo_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                convex_pre, combine_after_update, use_sh_x);
        } else {
            hyper_ihc4_kernel<0, 128><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, pw_c.data_ptr(), pp_c.data_ptr(), po_c.data_ptr(),
                bw_c.data_ptr(), bp_c.data_ptr(), bo_c.data_ptr(),
                alpha_c.data_ptr<float>(), nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, pw_dtype, pp_dtype, po_dtype,
                bw_dtype, bp_dtype, bo_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                convex_pre, combine_after_update, use_sh_x);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h_out, x_norm, x_i8, x_sc};
}

std::vector<torch::Tensor> mate_cuda_hyper_mega_mhc(
    torch::Tensor h_state,
    c10::optional<torch::Tensor> sublayer_out,
    torch::Tensor phi_all,
    torch::Tensor b_pre,
    torch::Tensor b_post,
    torch::Tensor b_res,
    torch::Tensor alpha_scales,
    c10::optional<torch::Tensor> phi_rms_weight,
    torch::Tensor norm_weight,
    c10::optional<torch::Tensor> signs_in,
    double eps,
    double weight_offset,
    int64_t sinkhorn_iters,
    double sinkhorn_eps,
    int64_t padded_in,
    int64_t subspace_dim,
    bool combine_after_update,
    c10::optional<torch::Tensor> h_state_out_opt,
    c10::optional<torch::Tensor> x_norm_out_opt,
    c10::optional<torch::Tensor> x_i8_out_opt,
    c10::optional<torch::Tensor> x_scales_out_opt,
    c10::optional<torch::Tensor> gates_out_opt) {
    TORCH_CHECK(h_state.is_cuda() && phi_all.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(b_pre.is_cuda() && b_post.is_cuda() && b_res.is_cuda(), "biases must be CUDA");
    TORCH_CHECK(alpha_scales.is_cuda() && norm_weight.is_cuda(), "scales/norm_weight must be CUDA");
    TORCH_CHECK(h_state.dim() == 3, "h_state must be 3D [M, N, D]");

    const int64_t batch_m = h_state.size(0);
    const int64_t n_branches = h_state.size(1);
    const int64_t hidden_size = h_state.size(2);
    const int64_t n_gates = 2 * n_branches + n_branches * n_branches;
    TORCH_CHECK(n_branches >= 1 && n_branches <= HYPER_MAX_BRANCHES,
                "n_branches must be in [1, 8]");
    TORCH_CHECK(phi_all.dim() == 2 && phi_all.size(0) == n_gates &&
                (phi_all.size(1) == n_branches * hidden_size || phi_all.size(1) == hidden_size),
                "phi_all must have shape [2*N + N*N, N*D] or [2*N + N*N, D]");
    const int64_t d_in = phi_all.size(1);
    TORCH_CHECK(b_pre.numel() == n_branches && b_post.numel() == n_branches &&
                b_res.numel() == n_branches * n_branches, "bias shapes must match n_branches");
    TORCH_CHECK(alpha_scales.numel() == 3, "alpha_scales must have 3 elements");
    TORCH_CHECK(norm_weight.numel() == hidden_size, "norm_weight length must match D");

    c10::cuda::CUDAGuard device_guard(h_state.device());
    auto h_c = h_state.contiguous();
    auto phi_c = phi_all.contiguous();
    auto bp_c = b_pre.contiguous();
    auto bo_c = b_post.contiguous();
    auto br_c = b_res.contiguous();
    auto alpha_c = alpha_scales.to(torch::kFloat32).contiguous();
    auto nw_c = norm_weight.contiguous();

    torch::Tensor sub_c;
    const void* sub_ptr = nullptr;
    int sub_dtype = 0;
    if (sublayer_out.has_value() && sublayer_out.value().defined() && sublayer_out.value().numel() > 0) {
        sub_c = sublayer_out.value().contiguous();
        TORCH_CHECK(sub_c.is_cuda() && sub_c.dim() == 2 &&
                    sub_c.size(0) == batch_m && sub_c.size(1) == hidden_size,
                    "sublayer_out must be CUDA [M, D]");
        sub_ptr = sub_c.data_ptr();
        sub_dtype = hyper_dtype_to_code(sub_c.scalar_type());
    }

    torch::Tensor prms_c;
    const void* prms_ptr = nullptr;
    int prms_dtype = 0;
    if (phi_rms_weight.has_value() && phi_rms_weight.value().defined() && phi_rms_weight.value().numel() > 0) {
        prms_c = phi_rms_weight.value().contiguous();
        TORCH_CHECK(prms_c.is_cuda() && prms_c.numel() == d_in,
                    "phi_rms_weight must be CUDA with numel == phi_all.size(1)");
        prms_ptr = prms_c.data_ptr();
        prms_dtype = hyper_dtype_to_code(prms_c.scalar_type());
    }

    bool has_signs = false;
    torch::Tensor signs_c;
    int sign_is_i8 = 1;
    int64_t n_groups = 0;
    check_fwht_args(signs_in, hidden_size, padded_in, subspace_dim,
                    has_signs, signs_c, sign_is_i8, n_groups);

    auto h_out = resolve_out_tensor(
        h_state_out_opt, {batch_m, n_branches, hidden_size}, h_c.options(), "h_state_out");
    auto x_norm = resolve_out_tensor(
        x_norm_out_opt, {batch_m, hidden_size}, h_c.options(), "x_norm_out");
    torch::Tensor x_i8;
    torch::Tensor x_sc;
    if (has_signs) {
        x_i8 = resolve_out_tensor(
            x_i8_out_opt, {batch_m, padded_in}, h_c.options().dtype(torch::kChar), "x_i8_out");
        x_sc = resolve_out_tensor(
            x_scales_out_opt, {batch_m, n_groups}, h_c.options().dtype(torch::kFloat32), "x_scales_out");
    } else {
        x_i8 = torch::empty({0}, h_c.options().dtype(torch::kChar));
        x_sc = torch::empty({0}, h_c.options().dtype(torch::kFloat32));
    }

    float* gates_ptr = nullptr;
    torch::Tensor gates_t;
    if (gates_out_opt.has_value() && gates_out_opt.value().defined() && gates_out_opt.value().numel() > 0) {
        gates_t = resolve_out_tensor(
            gates_out_opt, {batch_m, n_gates}, h_c.options().dtype(torch::kFloat32), "gates_out");
        gates_ptr = gates_t.data_ptr<float>();
    }

    if (batch_m == 0) {
        return {h_out, x_norm, x_i8, x_sc};
    }

    const bool use_sh_x = hidden_size <= HYPER_MAX_SH_FLOATS;
    const size_t smem_bytes = use_sh_x ? static_cast<size_t>(hidden_size) * sizeof(float) : 0u;

    const int state_dtype = hyper_dtype_to_code(h_c.scalar_type());
    const int phi_dtype = hyper_dtype_to_code(phi_c.scalar_type());
    const int bp_dtype = hyper_dtype_to_code(bp_c.scalar_type());
    const int bo_dtype = hyper_dtype_to_code(bo_c.scalar_type());
    const int br_dtype = hyper_dtype_to_code(br_c.scalar_type());
    const int nw_dtype = hyper_dtype_to_code(nw_c.scalar_type());
    const void* signs_ptr = has_signs ? signs_c.data_ptr() : nullptr;
    int8_t* x_i8_ptr = has_signs ? x_i8.data_ptr<int8_t>() : nullptr;
    float* x_sc_ptr = has_signs ? x_sc.data_ptr<float>() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(static_cast<unsigned int>(batch_m));
    const dim3 block(HYPER_THREADS);

    if (n_branches == 4) {
        if (has_signs && subspace_dim == 64) {
            hyper_mega_mhc_kernel<4, 64><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, phi_c.data_ptr(),
                bp_c.data_ptr(), bo_c.data_ptr(), br_c.data_ptr(),
                alpha_c.data_ptr<float>(), prms_ptr, nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(d_in), static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, phi_dtype, bp_dtype, bo_dtype, br_dtype,
                prms_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                combine_after_update, use_sh_x);
        } else {
            hyper_mega_mhc_kernel<4, 128><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, phi_c.data_ptr(),
                bp_c.data_ptr(), bo_c.data_ptr(), br_c.data_ptr(),
                alpha_c.data_ptr<float>(), prms_ptr, nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(d_in), static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, phi_dtype, bp_dtype, bo_dtype, br_dtype,
                prms_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                combine_after_update, use_sh_x);
        }
    } else {
        if (has_signs && subspace_dim == 64) {
            hyper_mega_mhc_kernel<0, 64><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, phi_c.data_ptr(),
                bp_c.data_ptr(), bo_c.data_ptr(), br_c.data_ptr(),
                alpha_c.data_ptr<float>(), prms_ptr, nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(d_in), static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, phi_dtype, bp_dtype, bo_dtype, br_dtype,
                prms_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                combine_after_update, use_sh_x);
        } else {
            hyper_mega_mhc_kernel<0, 128><<<grid, block, smem_bytes, stream>>>(
                h_c.data_ptr(), sub_ptr, phi_c.data_ptr(),
                bp_c.data_ptr(), bo_c.data_ptr(), br_c.data_ptr(),
                alpha_c.data_ptr<float>(), prms_ptr, nw_c.data_ptr(), signs_ptr,
                h_out.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, gates_ptr,
                static_cast<int>(n_branches), static_cast<int>(hidden_size),
                static_cast<int>(d_in), static_cast<int>(padded_in), static_cast<int>(n_groups),
                state_dtype, sub_dtype, phi_dtype, bp_dtype, bo_dtype, br_dtype,
                prms_dtype, nw_dtype, sign_is_i8,
                static_cast<float>(eps), static_cast<float>(weight_offset),
                static_cast<int>(sinkhorn_iters), static_cast<float>(sinkhorn_eps),
                combine_after_update, use_sh_x);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h_out, x_norm, x_i8, x_sc};
}

std::vector<torch::Tensor> mate_cuda_inkling_block_attn_res(
    torch::Tensor depth_hist,
    torch::Tensor q_proj,
    c10::optional<torch::Tensor> key_norm_weight,
    c10::optional<torch::Tensor> out_norm_weight,
    c10::optional<torch::Tensor> signs_in,
    double attn_scale,
    double eps,
    double weight_offset,
    int64_t padded_in,
    int64_t subspace_dim,
    c10::optional<torch::Tensor> h_res_out_opt,
    c10::optional<torch::Tensor> x_norm_out_opt,
    c10::optional<torch::Tensor> x_i8_out_opt,
    c10::optional<torch::Tensor> x_scales_out_opt,
    c10::optional<torch::Tensor> attn_weights_out_opt) {
    TORCH_CHECK(depth_hist.is_cuda() && q_proj.is_cuda(), "depth_hist and q_proj must be CUDA");
    TORCH_CHECK(depth_hist.dim() == 3, "depth_hist must be 3D [M, K, D]");

    const int64_t batch_m = depth_hist.size(0);
    const int64_t num_hist = depth_hist.size(1);
    const int64_t hidden_size = depth_hist.size(2);
    TORCH_CHECK(num_hist >= 1 && num_hist <= HYPER_MAX_HIST,
                "depth_hist K must be in [1, 64]");
    TORCH_CHECK(q_proj.numel() == hidden_size, "q_proj length must match D");

    c10::cuda::CUDAGuard device_guard(depth_hist.device());
    auto hist_c = depth_hist.contiguous();
    auto q_c = q_proj.contiguous();

    torch::Tensor kw_c;
    const void* kw_ptr = nullptr;
    int kw_dtype = 0;
    if (key_norm_weight.has_value() && key_norm_weight.value().defined() && key_norm_weight.value().numel() > 0) {
        kw_c = key_norm_weight.value().contiguous();
        TORCH_CHECK(kw_c.is_cuda() && kw_c.numel() == hidden_size,
                    "key_norm_weight must be CUDA of length D");
        kw_ptr = kw_c.data_ptr();
        kw_dtype = hyper_dtype_to_code(kw_c.scalar_type());
    }

    torch::Tensor ow_c;
    const void* ow_ptr = nullptr;
    int ow_dtype = 0;
    if (out_norm_weight.has_value() && out_norm_weight.value().defined() && out_norm_weight.value().numel() > 0) {
        ow_c = out_norm_weight.value().contiguous();
        TORCH_CHECK(ow_c.is_cuda() && ow_c.numel() == hidden_size,
                    "out_norm_weight must be CUDA of length D");
        ow_ptr = ow_c.data_ptr();
        ow_dtype = hyper_dtype_to_code(ow_c.scalar_type());
    }

    bool has_signs = false;
    torch::Tensor signs_c;
    int sign_is_i8 = 1;
    int64_t n_groups = 0;
    check_fwht_args(signs_in, hidden_size, padded_in, subspace_dim,
                    has_signs, signs_c, sign_is_i8, n_groups);

    auto h_res = resolve_out_tensor(
        h_res_out_opt, {batch_m, hidden_size}, hist_c.options(), "h_res_out");
    auto x_norm = resolve_out_tensor(
        x_norm_out_opt, {batch_m, hidden_size}, hist_c.options(), "x_norm_out");
    torch::Tensor x_i8;
    torch::Tensor x_sc;
    if (has_signs) {
        x_i8 = resolve_out_tensor(
            x_i8_out_opt, {batch_m, padded_in}, hist_c.options().dtype(torch::kChar), "x_i8_out");
        x_sc = resolve_out_tensor(
            x_scales_out_opt, {batch_m, n_groups}, hist_c.options().dtype(torch::kFloat32), "x_scales_out");
    } else {
        x_i8 = torch::empty({0}, hist_c.options().dtype(torch::kChar));
        x_sc = torch::empty({0}, hist_c.options().dtype(torch::kFloat32));
    }

    float* aw_ptr = nullptr;
    torch::Tensor aw_t;
    if (attn_weights_out_opt.has_value() && attn_weights_out_opt.value().defined() &&
        attn_weights_out_opt.value().numel() > 0) {
        aw_t = resolve_out_tensor(
            attn_weights_out_opt, {batch_m, num_hist},
            hist_c.options().dtype(torch::kFloat32), "attn_weights_out");
        aw_ptr = aw_t.data_ptr<float>();
    }

    if (batch_m == 0) {
        return {h_res, x_norm, x_i8, x_sc};
    }

    const bool use_sh_x = hidden_size <= HYPER_MAX_SH_FLOATS;
    const size_t smem_bytes = use_sh_x ? static_cast<size_t>(hidden_size) * sizeof(float) : 0u;
    const int hist_dtype = hyper_dtype_to_code(hist_c.scalar_type());
    const int q_dtype = hyper_dtype_to_code(q_c.scalar_type());
    const void* signs_ptr = has_signs ? signs_c.data_ptr() : nullptr;
    int8_t* x_i8_ptr = has_signs ? x_i8.data_ptr<int8_t>() : nullptr;
    float* x_sc_ptr = has_signs ? x_sc.data_ptr<float>() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(static_cast<unsigned int>(batch_m));
    const dim3 block(HYPER_THREADS);

    if (has_signs && subspace_dim == 64) {
        inkling_block_attn_res_kernel<64><<<grid, block, smem_bytes, stream>>>(
            hist_c.data_ptr(), q_c.data_ptr(), kw_ptr, ow_ptr, signs_ptr,
            h_res.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, aw_ptr,
            static_cast<int>(num_hist), static_cast<int>(hidden_size),
            static_cast<int>(padded_in), static_cast<int>(n_groups),
            hist_dtype, q_dtype, kw_dtype, ow_dtype, sign_is_i8,
            static_cast<float>(attn_scale), static_cast<float>(eps),
            static_cast<float>(weight_offset), use_sh_x);
    } else {
        inkling_block_attn_res_kernel<128><<<grid, block, smem_bytes, stream>>>(
            hist_c.data_ptr(), q_c.data_ptr(), kw_ptr, ow_ptr, signs_ptr,
            h_res.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr, aw_ptr,
            static_cast<int>(num_hist), static_cast<int>(hidden_size),
            static_cast<int>(padded_in), static_cast<int>(n_groups),
            hist_dtype, q_dtype, kw_dtype, ow_dtype, sign_is_i8,
            static_cast<float>(attn_scale), static_cast<float>(eps),
            static_cast<float>(weight_offset), use_sh_x);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h_res, x_norm, x_i8, x_sc};
}

namespace {

struct InklingStreamKey {
    int dev_idx;
    uintptr_t stream_ptr;

    bool operator==(const InklingStreamKey& other) const {
        return dev_idx == other.dev_idx && stream_ptr == other.stream_ptr;
    }
};

struct InklingStreamKeyHash {
    size_t operator()(const InklingStreamKey& k) const {
        return static_cast<size_t>(k.dev_idx) * 1315423911ULL ^
               (static_cast<size_t>(k.stream_ptr) >> 4);
    }
};

struct InklingCtrlWorkspace {
    torch::Tensor u_f;
    torch::Tensor u_g;
    torch::Tensor x_eff;
};

static inline torch::Tensor inkling_ensure_f32_buf(
    torch::Tensor& cached,
    int64_t need_elems,
    const torch::Device& device,
    bool is_capturing) {
    const int64_t req = (need_elems > 0) ? need_elems : 1;
    if (cached.defined() && cached.numel() >= req) {
        return cached;
    }
    auto fresh = torch::empty({req}, torch::TensorOptions().device(device).dtype(torch::kFloat32));
    if (!is_capturing) {
        cached = fresh;
    }
    return fresh;
}

static inline InklingCtrlWorkspace inkling_acquire_ctrl_ws(
    const torch::Device& device,
    cudaStream_t stream,
    int64_t need_u,
    int64_t need_x_eff,
    bool need_hist_buf) {
    static std::mutex mu;
    static std::unordered_map<InklingStreamKey, InklingCtrlWorkspace, InklingStreamKeyHash> cache;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);

    const InklingStreamKey key{
        static_cast<int>(device.index()),
        reinterpret_cast<uintptr_t>(stream)};

    std::lock_guard<std::mutex> lock(mu);
    InklingCtrlWorkspace& ws = cache[key];
    InklingCtrlWorkspace out;
    out.u_f = inkling_ensure_f32_buf(ws.u_f, need_u, device, is_capturing);
    out.u_g = inkling_ensure_f32_buf(ws.u_g, need_u, device, is_capturing);
    if (need_hist_buf) {
        out.x_eff = inkling_ensure_f32_buf(ws.x_eff, need_x_eff, device, is_capturing);
    }
    return out;
}

}  // namespace

std::vector<torch::Tensor> mate_cuda_inkling_ctrl(
    c10::optional<torch::Tensor> x_in,
    torch::Tensor m_in,
    torch::Tensor w_f_down,
    torch::Tensor w_f_up,
    torch::Tensor w_g_down,
    torch::Tensor w_g_up,
    c10::optional<torch::Tensor> b_f_down,
    c10::optional<torch::Tensor> b_f_up,
    c10::optional<torch::Tensor> b_g_down,
    c10::optional<torch::Tensor> b_g_up,
    c10::optional<torch::Tensor> depth_hist,
    c10::optional<torch::Tensor> q_proj,
    c10::optional<torch::Tensor> key_norm_weight,
    c10::optional<torch::Tensor> out_norm_weight,
    c10::optional<torch::Tensor> signs_in,
    double attn_scale,
    double eps,
    double weight_offset,
    int64_t padded_in,
    int64_t subspace_dim,
    c10::optional<torch::Tensor> y_ctrl_out_opt,
    c10::optional<torch::Tensor> x_norm_out_opt,
    c10::optional<torch::Tensor> x_i8_out_opt,
    c10::optional<torch::Tensor> x_scales_out_opt) {
    TORCH_CHECK(m_in.is_cuda() && w_f_down.is_cuda() && w_f_up.is_cuda() &&
                w_g_down.is_cuda() && w_g_up.is_cuda(), "controller inputs must be CUDA");
    TORCH_CHECK(w_f_down.dim() == 3 && w_f_up.dim() == 3 &&
                w_g_down.dim() == 3 && w_g_up.dim() == 3,
                "controller weights must be 3D [C, R, D_in/D]");

    const int64_t num_ctrls = w_f_down.size(0);
    const int64_t rank_r = w_f_down.size(1);
    const int64_t d_in = w_f_down.size(2);
    const int64_t hidden_size = w_f_up.size(2);
    TORCH_CHECK(num_ctrls >= 1 && rank_r >= 1 && hidden_size >= 1,
                "invalid controller dimensions");
    TORCH_CHECK(w_f_up.size(0) == num_ctrls && w_f_up.size(1) == rank_r &&
                w_g_down.size(0) == num_ctrls && w_g_down.size(1) == rank_r &&
                w_g_down.size(2) == d_in && w_g_up.size(0) == num_ctrls &&
                w_g_up.size(1) == rank_r && w_g_up.size(2) == hidden_size,
                "controller weight shapes mismatch");
    TORCH_CHECK(d_in == hidden_size || d_in == 2 * hidden_size,
                "w_down last dim must be D or 2*D");

    const bool has_hist = (depth_hist.has_value() && depth_hist.value().defined() && depth_hist.value().numel() > 0);
    const bool has_x = (x_in.has_value() && x_in.value().defined() && x_in.value().numel() > 0);
    TORCH_CHECK(has_hist || has_x, "either x_in or depth_hist must be provided");

    c10::cuda::CUDAGuard device_guard(m_in.device());
    torch::Tensor x_c;
    const void* x_ptr = nullptr;
    int x_dtype = 0;
    torch::Tensor hist_c;
    const void* hist_ptr = nullptr;
    int hist_dtype = 0;
    int64_t num_hist = 0;
    int64_t batch_m = 0;
    torch::TensorOptions base_opts = m_in.options();

    if (has_hist) {
        hist_c = depth_hist.value().contiguous();
        TORCH_CHECK(hist_c.is_cuda() && hist_c.dim() == 3 && hist_c.size(2) == hidden_size,
                    "depth_hist must be CUDA [M, K, D]");
        TORCH_CHECK(q_proj.has_value() && q_proj.value().defined() && q_proj.value().numel() == hidden_size,
                    "q_proj of length D is required when depth_hist is provided");
        batch_m = hist_c.size(0);
        num_hist = hist_c.size(1);
        TORCH_CHECK(num_hist >= 1 && num_hist <= HYPER_MAX_HIST, "depth_hist K must be in [1, 64]");
        hist_ptr = hist_c.data_ptr();
        hist_dtype = hyper_dtype_to_code(hist_c.scalar_type());
        base_opts = hist_c.options();
    } else {
        x_c = x_in.value().contiguous();
        TORCH_CHECK(x_c.is_cuda() && x_c.dim() == 2 && x_c.size(1) == hidden_size,
                    "x_in must be CUDA [M, D]");
        batch_m = x_c.size(0);
        x_ptr = x_c.data_ptr();
        x_dtype = hyper_dtype_to_code(x_c.scalar_type());
        base_opts = x_c.options();
    }

    auto m_c = m_in.contiguous();
    bool m_has_ctrl_dim = false;
    if (m_c.dim() == 3) {
        TORCH_CHECK(m_c.size(0) == batch_m && m_c.size(1) == num_ctrls && m_c.size(2) == hidden_size,
                    "3D m_in must be [M, C, D]");
        m_has_ctrl_dim = true;
    } else {
        TORCH_CHECK(m_c.dim() == 2 && m_c.size(0) == batch_m && m_c.size(1) == hidden_size,
                    "2D m_in must be [M, D]");
    }

    auto wfd_c = w_f_down.contiguous();
    auto wfu_c = w_f_up.contiguous();
    auto wgd_c = w_g_down.contiguous();
    auto wgu_c = w_g_up.contiguous();

    torch::Tensor bfd_c, bfu_c, bgd_c, bgu_c, q_c, kw_c, ow_c;
    const void* bfd_ptr = nullptr; int bfd_dtype = 0;
    const void* bfu_ptr = nullptr; int bfu_dtype = 0;
    const void* bgd_ptr = nullptr; int bgd_dtype = 0;
    const void* bgu_ptr = nullptr; int bgu_dtype = 0;
    const void* q_ptr = nullptr; int q_dtype = 0;
    const void* kw_ptr = nullptr; int kw_dtype = 0;
    const void* ow_ptr = nullptr; int ow_dtype = 0;
    bool norm_has_ctrl_dim = false;

    if (b_f_down.has_value() && b_f_down.value().defined() && b_f_down.value().numel() > 0) {
        bfd_c = b_f_down.value().contiguous();
        TORCH_CHECK(bfd_c.is_cuda() && bfd_c.numel() == num_ctrls * rank_r, "b_f_down shape mismatch");
        bfd_ptr = bfd_c.data_ptr();
        bfd_dtype = hyper_dtype_to_code(bfd_c.scalar_type());
    }
    if (b_f_up.has_value() && b_f_up.value().defined() && b_f_up.value().numel() > 0) {
        bfu_c = b_f_up.value().contiguous();
        TORCH_CHECK(bfu_c.is_cuda() && bfu_c.numel() == num_ctrls * hidden_size, "b_f_up shape mismatch");
        bfu_ptr = bfu_c.data_ptr();
        bfu_dtype = hyper_dtype_to_code(bfu_c.scalar_type());
    }
    if (b_g_down.has_value() && b_g_down.value().defined() && b_g_down.value().numel() > 0) {
        bgd_c = b_g_down.value().contiguous();
        TORCH_CHECK(bgd_c.is_cuda() && bgd_c.numel() == num_ctrls * rank_r, "b_g_down shape mismatch");
        bgd_ptr = bgd_c.data_ptr();
        bgd_dtype = hyper_dtype_to_code(bgd_c.scalar_type());
    }
    if (b_g_up.has_value() && b_g_up.value().defined() && b_g_up.value().numel() > 0) {
        bgu_c = b_g_up.value().contiguous();
        TORCH_CHECK(bgu_c.is_cuda() && bgu_c.numel() == num_ctrls * hidden_size, "b_g_up shape mismatch");
        bgu_ptr = bgu_c.data_ptr();
        bgu_dtype = hyper_dtype_to_code(bgu_c.scalar_type());
    }
    if (has_hist) {
        q_c = q_proj.value().contiguous();
        TORCH_CHECK(q_c.is_cuda(), "q_proj must be CUDA");
        q_ptr = q_c.data_ptr();
        q_dtype = hyper_dtype_to_code(q_c.scalar_type());
        if (key_norm_weight.has_value() && key_norm_weight.value().defined() && key_norm_weight.value().numel() > 0) {
            kw_c = key_norm_weight.value().contiguous();
            TORCH_CHECK(kw_c.is_cuda() && kw_c.numel() == hidden_size, "key_norm_weight mismatch");
            kw_ptr = kw_c.data_ptr();
            kw_dtype = hyper_dtype_to_code(kw_c.scalar_type());
        }
    }
    if (out_norm_weight.has_value() && out_norm_weight.value().defined() && out_norm_weight.value().numel() > 0) {
        ow_c = out_norm_weight.value().contiguous();
        TORCH_CHECK(ow_c.is_cuda(), "out_norm_weight must be CUDA");
        if (ow_c.dim() == 2) {
            TORCH_CHECK(ow_c.size(0) == num_ctrls && ow_c.size(1) == hidden_size,
                        "2D out_norm_weight must be [C, D]");
            norm_has_ctrl_dim = true;
        } else {
            TORCH_CHECK(ow_c.numel() == hidden_size, "1D out_norm_weight must be [D]");
        }
        ow_ptr = ow_c.data_ptr();
        ow_dtype = hyper_dtype_to_code(ow_c.scalar_type());
    }

    bool has_signs = false;
    torch::Tensor signs_c;
    int sign_is_i8 = 1;
    int64_t n_groups = 0;
    check_fwht_args(signs_in, hidden_size, padded_in, subspace_dim,
                    has_signs, signs_c, sign_is_i8, n_groups, num_ctrls);
    const bool signs_has_ctrl_dim = has_signs && (signs_c.dim() == 2);

    auto y_ctrl = resolve_out_tensor(
        y_ctrl_out_opt, {batch_m, num_ctrls, hidden_size}, base_opts, "y_ctrl_out");
    auto x_norm = resolve_out_tensor(
        x_norm_out_opt, {batch_m, num_ctrls, hidden_size}, base_opts, "x_norm_out");
    torch::Tensor x_i8;
    torch::Tensor x_sc;
    if (has_signs) {
        x_i8 = resolve_out_tensor(
            x_i8_out_opt, {batch_m, num_ctrls, padded_in},
            base_opts.dtype(torch::kChar), "x_i8_out");
        x_sc = resolve_out_tensor(
            x_scales_out_opt, {batch_m, num_ctrls, n_groups},
            base_opts.dtype(torch::kFloat32), "x_scales_out");
    } else {
        x_i8 = torch::empty({0}, base_opts.dtype(torch::kChar));
        x_sc = torch::empty({0}, base_opts.dtype(torch::kFloat32));
    }

    if (batch_m == 0) {
        return {y_ctrl, x_norm, x_i8, x_sc};
    }

    const int r_aligned = static_cast<int>(((rank_r + 3) / 4) * 4);
    const bool use_sh_x = (2 * r_aligned + hidden_size) <= HYPER_MAX_SH_FLOATS;
    const size_t smem_bytes = static_cast<size_t>(
        2 * r_aligned + (use_sh_x ? hidden_size : 0)) * sizeof(float);
    TORCH_CHECK(smem_bytes <= static_cast<size_t>(HYPER_MAX_SH_FLOATS) * sizeof(float),
                "controller rank_r exceeds single-CTA shared memory budget");

    const int m_dtype = hyper_dtype_to_code(m_c.scalar_type());
    const int wfd_dtype = hyper_dtype_to_code(wfd_c.scalar_type());
    const int wfu_dtype = hyper_dtype_to_code(wfu_c.scalar_type());
    const int wgd_dtype = hyper_dtype_to_code(wgd_c.scalar_type());
    const int wgu_dtype = hyper_dtype_to_code(wgu_c.scalar_type());
    const void* signs_ptr = has_signs ? signs_c.data_ptr() : nullptr;
    int8_t* x_i8_ptr = has_signs ? x_i8.data_ptr<int8_t>() : nullptr;
    float* x_sc_ptr = has_signs ? x_sc.data_ptr<float>() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t total_mc = batch_m * num_ctrls;
    const bool use_split_grid = (total_mc < 32 && (2 * r_aligned) <= HYPER_MAX_SH_FLOATS);

    if (use_split_grid) {
        auto ws = inkling_acquire_ctrl_ws(
            m_c.device(), stream, total_mc * rank_r, batch_m * hidden_size, has_hist);
        const void* x_src_ptr = x_ptr;
        int x_src_dtype = x_dtype;
        if (has_hist) {
            inkling_ctrl_hist_x_kernel<<<
                dim3(static_cast<unsigned int>(batch_m)), dim3(HYPER_THREADS), 0, stream>>>(
                hist_ptr, q_ptr, kw_ptr, ws.x_eff.data_ptr<float>(),
                static_cast<int>(hidden_size), static_cast<int>(num_hist),
                hist_dtype, q_dtype, kw_dtype,
                static_cast<float>(attn_scale), static_cast<float>(eps),
                static_cast<float>(weight_offset));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            x_src_ptr = ws.x_eff.data_ptr();
            x_src_dtype = 0;
        }

        const dim3 down_grid(
            static_cast<unsigned int>(rank_r),
            static_cast<unsigned int>(total_mc));
        inkling_ctrl_down_split_kernel<<<down_grid, dim3(HYPER_THREADS), 0, stream>>>(
            x_src_ptr, m_c.data_ptr(),
            wfd_c.data_ptr(), wgd_c.data_ptr(),
            bfd_ptr, bgd_ptr,
            ws.u_f.data_ptr<float>(), ws.u_g.data_ptr<float>(),
            static_cast<int>(num_ctrls), static_cast<int>(rank_r),
            static_cast<int>(hidden_size), static_cast<int>(d_in),
            m_has_ctrl_dim, x_src_dtype, m_dtype,
            wfd_dtype, wgd_dtype, bfd_dtype, bgd_dtype);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const int out_dtype = has_hist ? hist_dtype : x_dtype;
        const bool need_epilogue = (ow_ptr != nullptr || has_signs);
        const dim3 up_grid(
            static_cast<unsigned int>((hidden_size + 31) / 32),
            static_cast<unsigned int>(total_mc));
        const size_t up_smem_bytes = static_cast<size_t>(2 * r_aligned) * sizeof(float);
        inkling_ctrl_up_split_kernel<<<up_grid, dim3(128), up_smem_bytes, stream>>>(
            x_src_ptr, m_c.data_ptr(),
            ws.u_f.data_ptr<float>(), ws.u_g.data_ptr<float>(),
            wfu_c.data_ptr(), wgu_c.data_ptr(),
            bfu_ptr, bgu_ptr,
            y_ctrl.data_ptr(), x_norm.data_ptr(),
            static_cast<int>(num_ctrls), static_cast<int>(rank_r),
            static_cast<int>(hidden_size), m_has_ctrl_dim, !need_epilogue,
            x_src_dtype, m_dtype, wfu_dtype, wgu_dtype, bfu_dtype, bgu_dtype, out_dtype);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (need_epilogue) {
            const dim3 epi_grid(
                static_cast<unsigned int>(batch_m),
                static_cast<unsigned int>(num_ctrls));
            const bool epi_use_sh = (hidden_size <= HYPER_MAX_SH_FLOATS);
            const size_t epi_smem_bytes =
                epi_use_sh ? (static_cast<size_t>(hidden_size) * sizeof(float)) : 0;
            if (has_signs && subspace_dim == 64) {
                inkling_ctrl_epilogue_kernel<64><<<
                    epi_grid, dim3(HYPER_THREADS), epi_smem_bytes, stream>>>(
                    y_ctrl.data_ptr(), ow_ptr, signs_ptr,
                    x_norm.data_ptr(), x_i8_ptr, x_sc_ptr,
                    static_cast<int>(num_ctrls), static_cast<int>(hidden_size),
                    static_cast<int>(padded_in), static_cast<int>(n_groups),
                    norm_has_ctrl_dim, signs_has_ctrl_dim,
                    out_dtype, ow_dtype, sign_is_i8,
                    static_cast<float>(eps), static_cast<float>(weight_offset), epi_use_sh);
            } else {
                inkling_ctrl_epilogue_kernel<128><<<
                    epi_grid, dim3(HYPER_THREADS), epi_smem_bytes, stream>>>(
                    y_ctrl.data_ptr(), ow_ptr, signs_ptr,
                    x_norm.data_ptr(), x_i8_ptr, x_sc_ptr,
                    static_cast<int>(num_ctrls), static_cast<int>(hidden_size),
                    static_cast<int>(padded_in), static_cast<int>(n_groups),
                    norm_has_ctrl_dim, signs_has_ctrl_dim,
                    out_dtype, ow_dtype, sign_is_i8,
                    static_cast<float>(eps), static_cast<float>(weight_offset), epi_use_sh);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {y_ctrl, x_norm, x_i8, x_sc};
    }

    const dim3 grid(static_cast<unsigned int>(batch_m), static_cast<unsigned int>(num_ctrls));
    const dim3 block(HYPER_THREADS);

    if (has_signs && subspace_dim == 64) {
        inkling_ctrl_kernel<64><<<grid, block, smem_bytes, stream>>>(
            x_ptr, m_c.data_ptr(),
            wfd_c.data_ptr(), wfu_c.data_ptr(), wgd_c.data_ptr(), wgu_c.data_ptr(),
            bfd_ptr, bfu_ptr, bgd_ptr, bgu_ptr,
            hist_ptr, q_ptr, kw_ptr, ow_ptr, signs_ptr,
            y_ctrl.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr,
            static_cast<int>(num_ctrls), static_cast<int>(rank_r),
            static_cast<int>(hidden_size), static_cast<int>(d_in),
            static_cast<int>(num_hist), static_cast<int>(padded_in), static_cast<int>(n_groups),
            m_has_ctrl_dim, norm_has_ctrl_dim, signs_has_ctrl_dim,
            x_dtype, m_dtype, wfd_dtype, wfu_dtype, wgd_dtype, wgu_dtype,
            bfd_dtype, bfu_dtype, bgd_dtype, bgu_dtype,
            hist_dtype, q_dtype, kw_dtype, ow_dtype, sign_is_i8,
            static_cast<float>(attn_scale), static_cast<float>(eps),
            static_cast<float>(weight_offset), use_sh_x);
    } else {
        inkling_ctrl_kernel<128><<<grid, block, smem_bytes, stream>>>(
            x_ptr, m_c.data_ptr(),
            wfd_c.data_ptr(), wfu_c.data_ptr(), wgd_c.data_ptr(), wgu_c.data_ptr(),
            bfd_ptr, bfu_ptr, bgd_ptr, bgu_ptr,
            hist_ptr, q_ptr, kw_ptr, ow_ptr, signs_ptr,
            y_ctrl.data_ptr(), x_norm.data_ptr(), x_i8_ptr, x_sc_ptr,
            static_cast<int>(num_ctrls), static_cast<int>(rank_r),
            static_cast<int>(hidden_size), static_cast<int>(d_in),
            static_cast<int>(num_hist), static_cast<int>(padded_in), static_cast<int>(n_groups),
            m_has_ctrl_dim, norm_has_ctrl_dim, signs_has_ctrl_dim,
            x_dtype, m_dtype, wfd_dtype, wfu_dtype, wgd_dtype, wgu_dtype,
            bfd_dtype, bfu_dtype, bgd_dtype, bgu_dtype,
            hist_dtype, q_dtype, kw_dtype, ow_dtype, sign_is_i8,
            static_cast<float>(attn_scale), static_cast<float>(eps),
            static_cast<float>(weight_offset), use_sh_x);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y_ctrl, x_norm, x_i8, x_sc};
}

void register_hyper_res_ops(pybind11::module_& m) {
    namespace py = pybind11;
    m.attr("HYPER_GR4") = static_cast<int64_t>(HYPER_GR4);
    m.attr("HYPER_IHC4") = static_cast<int64_t>(HYPER_IHC4);
    m.attr("HYPER_MEGA_MHC") = static_cast<int64_t>(HYPER_MEGA_MHC);
    m.attr("HYPER_INKLING_CTRL") = static_cast<int64_t>(HYPER_INKLING_CTRL);

    m.def("mate_cuda_hyper_gr4", &mate_cuda_hyper_gr4,
          "Single-launch fused 4-branch Gated Residual (GR4) + RMSNorm + optional FWHT-INT8",
          py::arg("h_state"),
          py::arg("sublayer_out"),
          py::arg("w_down"),
          py::arg("w_up"),
          py::arg("b_pre"),
          py::arg("b_post"),
          py::arg("b_res"),
          py::arg("alpha_scales"),
          py::arg("norm_weight"),
          py::arg("signs_in") = c10::nullopt,
          py::arg("eps") = 1e-6,
          py::arg("weight_offset") = 0.0,
          py::arg("padded_in") = 0,
          py::arg("subspace_dim") = 128,
          py::arg("gate_act") = 2,
          py::arg("combine_after_update") = true,
          py::arg("h_state_out_opt") = c10::nullopt,
          py::arg("x_norm_out_opt") = c10::nullopt,
          py::arg("x_i8_out_opt") = c10::nullopt,
          py::arg("x_scales_out_opt") = c10::nullopt,
          py::arg("gates_out_opt") = c10::nullopt);

    m.def("mate_cuda_hyper_ihc4", &mate_cuda_hyper_ihc4,
          "Single-launch fused 4-branch implicit Hyper-Connections (iHC4) + RMSNorm + optional FWHT-INT8",
          py::arg("h_state"),
          py::arg("sublayer_out"),
          py::arg("phi_width"),
          py::arg("phi_pre"),
          py::arg("phi_post"),
          py::arg("b_width"),
          py::arg("b_pre"),
          py::arg("b_post"),
          py::arg("alpha_scales"),
          py::arg("norm_weight"),
          py::arg("signs_in") = c10::nullopt,
          py::arg("eps") = 1e-6,
          py::arg("weight_offset") = 0.0,
          py::arg("sinkhorn_iters") = 20,
          py::arg("sinkhorn_eps") = 1e-6,
          py::arg("convex_pre") = true,
          py::arg("padded_in") = 0,
          py::arg("subspace_dim") = 128,
          py::arg("combine_after_update") = true,
          py::arg("h_state_out_opt") = c10::nullopt,
          py::arg("x_norm_out_opt") = c10::nullopt,
          py::arg("x_i8_out_opt") = c10::nullopt,
          py::arg("x_scales_out_opt") = c10::nullopt,
          py::arg("gates_out_opt") = c10::nullopt);

    m.def("mate_cuda_hyper_mega_mhc", &mate_cuda_hyper_mega_mhc,
          "Single-launch fused Mega-mHC (Sinkhorn doubly-stochastic n x n) + RMSNorm + optional FWHT-INT8",
          py::arg("h_state"),
          py::arg("sublayer_out"),
          py::arg("phi_all"),
          py::arg("b_pre"),
          py::arg("b_post"),
          py::arg("b_res"),
          py::arg("alpha_scales"),
          py::arg("phi_rms_weight"),
          py::arg("norm_weight"),
          py::arg("signs_in") = c10::nullopt,
          py::arg("eps") = 1e-6,
          py::arg("weight_offset") = 0.0,
          py::arg("sinkhorn_iters") = 20,
          py::arg("sinkhorn_eps") = 1e-6,
          py::arg("padded_in") = 0,
          py::arg("subspace_dim") = 128,
          py::arg("combine_after_update") = true,
          py::arg("h_state_out_opt") = c10::nullopt,
          py::arg("x_norm_out_opt") = c10::nullopt,
          py::arg("x_i8_out_opt") = c10::nullopt,
          py::arg("x_scales_out_opt") = c10::nullopt,
          py::arg("gates_out_opt") = c10::nullopt);

    m.def("mate_cuda_inkling_block_attn_res", &mate_cuda_inkling_block_attn_res,
          "Single-launch Inkling 6-layer Block Attention Residual + optional RMSNorm + optional FWHT-INT8",
          py::arg("depth_hist"),
          py::arg("q_proj"),
          py::arg("key_norm_weight") = c10::nullopt,
          py::arg("out_norm_weight") = c10::nullopt,
          py::arg("signs_in") = c10::nullopt,
          py::arg("attn_scale") = 1.0,
          py::arg("eps") = 1e-6,
          py::arg("weight_offset") = 0.0,
          py::arg("padded_in") = 0,
          py::arg("subspace_dim") = 128,
          py::arg("h_res_out_opt") = c10::nullopt,
          py::arg("x_norm_out_opt") = c10::nullopt,
          py::arg("x_i8_out_opt") = c10::nullopt,
          py::arg("x_scales_out_opt") = c10::nullopt,
          py::arg("attn_weights_out_opt") = c10::nullopt);

    m.def("mate_cuda_inkling_ctrl", &mate_cuda_inkling_ctrl,
          "Single-launch Inkling rank-64 strict non-FMA FP32 cross-pass controllers + optional Block Attn Res + FWHT-INT8",
          py::arg("x_in"),
          py::arg("m_in"),
          py::arg("w_f_down"),
          py::arg("w_f_up"),
          py::arg("w_g_down"),
          py::arg("w_g_up"),
          py::arg("b_f_down") = c10::nullopt,
          py::arg("b_f_up") = c10::nullopt,
          py::arg("b_g_down") = c10::nullopt,
          py::arg("b_g_up") = c10::nullopt,
          py::arg("depth_hist") = c10::nullopt,
          py::arg("q_proj") = c10::nullopt,
          py::arg("key_norm_weight") = c10::nullopt,
          py::arg("out_norm_weight") = c10::nullopt,
          py::arg("signs_in") = c10::nullopt,
          py::arg("attn_scale") = 1.0,
          py::arg("eps") = 1e-6,
          py::arg("weight_offset") = 0.0,
          py::arg("padded_in") = 0,
          py::arg("subspace_dim") = 128,
          py::arg("y_ctrl_out_opt") = c10::nullopt,
          py::arg("x_norm_out_opt") = c10::nullopt,
          py::arg("x_i8_out_opt") = c10::nullopt,
          py::arg("x_scales_out_opt") = c10::nullopt);
}

}  // namespace mate_hyper
