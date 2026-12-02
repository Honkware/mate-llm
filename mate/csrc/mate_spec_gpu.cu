#include "mate_spec_gpu.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>
#include <pybind11/stl.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace mate_spec_gpu {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kVerifyThreads = 512;
constexpr int kWarpSize = 32;
constexpr int kMaxWarps = kBlockThreads / kWarpSize;
constexpr int kVerifyMaxWarps = kVerifyThreads / kWarpSize;

template <typename T>
__device__ __forceinline__ float load_as_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_as_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_as_f32<at::Half>(const at::Half* ptr, int64_t idx) {
    return __half2float(*reinterpret_cast<const __half*>(ptr + idx));
}

template <>
__device__ __forceinline__ float load_as_f32<at::BFloat16>(const at::BFloat16* ptr, int64_t idx) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(ptr + idx));
}

template <typename T>
__device__ __forceinline__ float store_and_round_f32(T* ptr, int64_t idx, float val);

template <>
__device__ __forceinline__ float store_and_round_f32<float>(float* ptr, int64_t idx, float val) {
    ptr[idx] = val;
    return val;
}

template <>
__device__ __forceinline__ float store_and_round_f32<at::Half>(at::Half* ptr, int64_t idx, float val) {
    __half h = __float2half(val);
    *reinterpret_cast<__half*>(ptr + idx) = h;
    return __half2float(h);
}

template <>
__device__ __forceinline__ float store_and_round_f32<at::BFloat16>(at::BFloat16* ptr, int64_t idx, float val) {
    __nv_bfloat16 b = __float2bfloat16(val);
    *reinterpret_cast<__nv_bfloat16*>(ptr + idx) = b;
    return __bfloat162float(b);
}

__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
#else
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000U));
#endif
}

__device__ __forceinline__ uint32_t f2_to_bf16x2_u32(float lo, float hi) {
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

__device__ __forceinline__ float sanitize_f32(float v) {
    if (isnan(v) || v < -1e30f) return -1e30f;
    if (v > 1e30f) return 1e30f;
    return v;
}

__device__ __forceinline__ float scale_f32(float v, float inv_temp) {
    if (isnan(v)) return -1e30f;
    float s = v * inv_temp;
    if (isnan(s) || s < -1e30f) return -1e30f;
    if (s > 1e30f) return 1e30f;
    return s;
}

template <typename T>
__device__ __forceinline__ float load_sanitized_f32(const T* ptr, int64_t idx) {
    return sanitize_f32(load_as_f32<T>(ptr, idx));
}

template <typename T>
__device__ __forceinline__ float load_scaled_f32(const T* ptr, int64_t idx, float inv_temp) {
    return scale_f32(load_as_f32<T>(ptr, idx), inv_temp);
}

template <typename T>
__device__ __forceinline__ bool is_vec4_aligned(const T* ptr) {
    constexpr uintptr_t kMask = static_cast<uintptr_t>(4 * sizeof(T) - 1);
    return (reinterpret_cast<uintptr_t>(ptr) & kMask) == 0U;
}

template <typename T>
__device__ __forceinline__ void load_vec4_f32(const T* ptr, int64_t base_idx, float out[4]);

template <>
__device__ __forceinline__ void load_vec4_f32<float>(const float* ptr, int64_t base_idx, float out[4]) {
    const float4 v = *reinterpret_cast<const float4*>(ptr + base_idx);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

template <>
__device__ __forceinline__ void load_vec4_f32<at::BFloat16>(const at::BFloat16* ptr, int64_t base_idx, float out[4]) {
    const uint2 v = *reinterpret_cast<const uint2*>(ptr + base_idx);
    const float2 a = bf16x2_to_f2(v.x);
    const float2 b = bf16x2_to_f2(v.y);
    out[0] = a.x;
    out[1] = a.y;
    out[2] = b.x;
    out[3] = b.y;
}

template <>
__device__ __forceinline__ void load_vec4_f32<at::Half>(const at::Half* ptr, int64_t base_idx, float out[4]) {
    const uint2 v = *reinterpret_cast<const uint2*>(ptr + base_idx);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    out[0] = a.x;
    out[1] = a.y;
    out[2] = b.x;
    out[3] = b.y;
}

// Counter-based Philox-4x32-10 PRNG returning 4 independent uint32 words per call.
__device__ __forceinline__ uint4 philox_u32x4(
    uint64_t seed,
    uint64_t step,
    uint32_t b,
    uint32_t pos,
    uint32_t sub) {
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFULL);
    uint32_t c0 = static_cast<uint32_t>(step & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>((step >> 32) & 0xFFFFFFFFULL);
    uint32_t c2 = (b << 16) ^ pos;
    uint32_t c3 = sub;
    constexpr uint32_t kMul0 = 0xD2511F53U;
    constexpr uint32_t kMul1 = 0xCD9E8D57U;
    constexpr uint32_t kWeyl0 = 0x9E3779B9U;
    constexpr uint32_t kWeyl1 = 0xBB67AE85U;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(kMul0) * static_cast<uint64_t>(c0);
        uint64_t p1 = static_cast<uint64_t>(kMul1) * static_cast<uint64_t>(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kWeyl0;
        k1 += kWeyl1;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ float philox_bits_to_uniform(uint32_t bits) {
    // Map to (0, 1) strictly avoiding exact 0.0 and 1.0.
    return (static_cast<float>(bits >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint32_t philox_u32(
    uint64_t seed,
    uint64_t step,
    uint32_t b,
    uint32_t pos,
    uint32_t sub) {
    return philox_u32x4(seed, step, b, pos, sub).x;
}

__device__ __forceinline__ float philox_uniform(
    uint64_t seed,
    uint64_t step,
    uint32_t b,
    uint32_t pos,
    uint32_t sub) {
    return philox_bits_to_uniform(philox_u32(seed, step, b, pos, sub));
}

__device__ __forceinline__ void warp_argmax(float& val, int64_t& idx) {
    #pragma unroll
    for (int off = kWarpSize / 2; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFU, val, off);
        int64_t oi = __shfl_down_sync(0xFFFFFFFFU, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float warp_sum(float val) {
    #pragma unroll
    for (int off = kWarpSize / 2; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFU, val, off);
    }
    return val;
}

__device__ __forceinline__ void online_softmax_add(float& m, float& s, float v) {
    if (s == 0.0f) {
        m = v;
        s = 1.0f;
    } else if (v > m) {
        s = s * expf(m - v) + 1.0f;
        m = v;
    } else {
        s += expf(v - m);
    }
}

__device__ __forceinline__ void online_softmax_add_argmax(
    float& m, int64_t& arg, float& s, float v, int64_t idx) {
    if (s == 0.0f) {
        m = v;
        arg = idx;
        s = 1.0f;
    } else if (v > m) {
        s = s * expf(m - v) + 1.0f;
        m = v;
        arg = idx;
    } else {
        if (v == m && idx < arg) {
            arg = idx;
        }
        s += expf(v - m);
    }
}

__device__ __forceinline__ void warp_online_softmax_argmax(
    float& m, int64_t& arg, float& s) {
    #pragma unroll
    for (int off = kWarpSize / 2; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFU, m, off);
        int64_t oa = __shfl_down_sync(0xFFFFFFFFU, arg, off);
        float os = __shfl_down_sync(0xFFFFFFFFU, s, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                arg = oa;
                s = os;
            } else {
                float m_new = fmaxf(m, om);
                if (om > m || (om == m && oa < arg)) {
                    arg = oa;
                }
                s = s * expf(m - m_new) + os * expf(om - m_new);
                m = m_new;
            }
        }
    }
}

__device__ __forceinline__ void warp_online_softmax(float& m, float& s) {
    #pragma unroll
    for (int off = kWarpSize / 2; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFU, m, off);
        float os = __shfl_down_sync(0xFFFFFFFFU, s, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                s = os;
            } else {
                float m_new = fmaxf(m, om);
                s = s * expf(m - m_new) + os * expf(om - m_new);
                m = m_new;
            }
        }
    }
}

__device__ __forceinline__ float compute_filtered_prob(
    float scaled_logit,
    int64_t idx,
    int64_t argmax_idx,
    float max_val,
    float min_p_f,
    float inv_z_min) {
    float e = expf(scaled_logit - max_val);
    if (idx != argmax_idx && min_p_f > 0.0f && e < min_p_f) {
        return 0.0f;
    }
    float p = e * inv_z_min;
    return fminf(fmaxf(p, 0.0f), 1.0f);
}

// 1-thread epilogue kernel so B > 1 blocks never race on step_counter[0].
__global__ void __launch_bounds__(1) increment_step_counter_kernel(
    int64_t* __restrict__ step_counter) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        step_counter[0] += 1;
    }
}

// Kernel 1a: Parallel argmax for every (b, pos) row in target_logits [B, K+1, V].
template <typename T>
__global__ void __launch_bounds__(kVerifyThreads) spec_row_argmax_kernel(
    const T* __restrict__ target_logits,
    int64_t* __restrict__ row_argmax,
    int64_t B,
    int64_t Kp1,
    int64_t V) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= B * Kp1) return;
    const T* row_ptr = target_logits + row * V;

    float best_v = -FLT_MAX;
    int64_t best_i = 0;
    const bool vec_ok = is_vec4_aligned<T>(row_ptr);
    const int64_t v_vec = vec_ok ? (V & ~3LL) : 0LL;
    for (int64_t i = static_cast<int64_t>(threadIdx.x) * 4; i < v_vec; i += kVerifyThreads * 4) {
        float vals[4];
        load_vec4_f32<T>(row_ptr, i, vals);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float v = sanitize_f32(vals[e]);
            int64_t idx = i + e;
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    for (int64_t i = v_vec + static_cast<int64_t>(threadIdx.x); i < V; i += kVerifyThreads) {
        float v = load_sanitized_f32<T>(row_ptr, i);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    warp_argmax(best_v, best_i);

    __shared__ float s_val[kVerifyMaxWarps];
    __shared__ int64_t s_idx[kVerifyMaxWarps];
    int lane = threadIdx.x & (kWarpSize - 1);
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < kVerifyMaxWarps) ? s_val[lane] : -FLT_MAX;
        int64_t i = (lane < kVerifyMaxWarps) ? s_idx[lane] : INT64_MAX;
        warp_argmax(v, i);
        if (lane == 0) {
            row_argmax[row] = i;
        }
    }
}

// Kernel 1b: Prefix match + rollback seq_len update on GPU (one thread per batch slot).
template <typename IdT>
__global__ void __launch_bounds__(128) spec_greedy_accept_kernel(
    const int64_t* __restrict__ row_argmax,
    const IdT* __restrict__ draft_ids,
    int32_t* __restrict__ seq_lens,
    int64_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_n_accepted,
    int64_t* __restrict__ out_next_token,
    int64_t B,
    int64_t K) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int64_t Kp1 = K + 1;
    const int64_t* arg_row = row_argmax + b * Kp1;
    const IdT* d_row = draft_ids + b * K;
    int64_t* o_row = out_tokens + b * Kp1;

    int32_t n_acc = 0;
    for (int64_t j = 0; j < K; ++j) {
        int64_t t_tok = arg_row[j];
        int64_t d_tok = static_cast<int64_t>(d_row[j]);
        if (t_tok == d_tok) {
            o_row[j] = d_tok;
            n_acc += 1;
        } else {
            o_row[j] = t_tok;
            out_n_accepted[b] = n_acc;
            out_next_token[b] = t_tok;
            seq_lens[b] += (1 + n_acc);
            return;
        }
    }
    // All K drafts accepted: emit bonus token from position K.
    int64_t bonus = arg_row[K];
    o_row[K] = bonus;
    out_n_accepted[b] = n_acc;
    out_next_token[b] = bonus;
    seq_lens[b] += (1 + n_acc);
}

// Kernel 2: Exact lossless stochastic rejection sampling (one CTA per batch slot b).
// Computes exact p_j and q_j softmax normalization over V in a single vectorized online-softmax
// pass in FP32, performs rejection checks for j=0..K-1, and samples exact residual (p - q)_+ or
// bonus p_K via 4-way Philox Gumbel-max (exact categorical sampling with zero extra workspace).
// Reads step_counter[0] without mutating it; increment_step_counter_kernel runs afterwards.
template <typename TargetT, typename DraftT, typename IdT>
__global__ void __launch_bounds__(kVerifyThreads) spec_stochastic_verify_kernel(
    const TargetT* __restrict__ target_logits,
    const DraftT* __restrict__ draft_logits,
    const IdT* __restrict__ draft_ids,
    int32_t* __restrict__ seq_lens,
    float inv_temp,
    uint64_t seed,
    const int64_t* __restrict__ step_counter,
    int64_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_n_accepted,
    int64_t* __restrict__ out_next_token,
    int64_t B,
    int64_t K,
    int64_t V) {
    int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= B) return;

    int lane = threadIdx.x & (kWarpSize - 1);
    int wid = threadIdx.x >> 5;
    __shared__ float s_pm[kVerifyMaxWarps];
    __shared__ float s_ps[kVerifyMaxWarps];
    __shared__ int64_t s_idx[kVerifyMaxWarps];
    __shared__ float s_qm[kVerifyMaxWarps];
    __shared__ float s_qs[kVerifyMaxWarps];
    __shared__ float s_p_max;
    __shared__ int64_t s_p_argmax;
    __shared__ float s_p_sum;
    __shared__ float s_q_max;
    __shared__ float s_q_sum;
    __shared__ int s_accepted;
    __shared__ uint64_t s_step;

    if (threadIdx.x == 0) {
        s_step = static_cast<uint64_t>(step_counter[0]);
    }
    __syncthreads();
    uint64_t step = s_step;

    int64_t Kp1 = K + 1;
    const TargetT* t_base = target_logits + b * Kp1 * V;
    const DraftT* d_base = draft_logits + b * K * V;
    const IdT* id_row = draft_ids + b * K;
    int64_t* o_row = out_tokens + b * Kp1;

    int32_t n_acc = 0;
    for (int64_t j = 0; j < K; ++j) {
        const TargetT* t_row = t_base + j * V;
        const DraftT* q_row = d_base + j * V;

        // Single-pass vectorized online softmax over V for both target and draft logits.
        float p_m = -FLT_MAX;
        int64_t p_arg = 0;
        float p_s = 0.0f;
        float q_m = -FLT_MAX;
        float q_s = 0.0f;

        const bool vec_ok = is_vec4_aligned<TargetT>(t_row) && is_vec4_aligned<DraftT>(q_row);
        const int64_t v_vec = vec_ok ? (V & ~3LL) : 0LL;

        for (int64_t i = static_cast<int64_t>(threadIdx.x) * 4; i < v_vec; i += kVerifyThreads * 4) {
            float pv4[4];
            float qv4[4];
            load_vec4_f32<TargetT>(t_row, i, pv4);
            load_vec4_f32<DraftT>(q_row, i, qv4);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                online_softmax_add_argmax(p_m, p_arg, p_s, scale_f32(pv4[e], inv_temp), i + e);
                online_softmax_add(q_m, q_s, scale_f32(qv4[e], inv_temp));
            }
        }
        for (int64_t i = v_vec + static_cast<int64_t>(threadIdx.x); i < V; i += kVerifyThreads) {
            online_softmax_add_argmax(p_m, p_arg, p_s, load_scaled_f32<TargetT>(t_row, i, inv_temp), i);
            online_softmax_add(q_m, q_s, load_scaled_f32<DraftT>(q_row, i, inv_temp));
        }

        warp_online_softmax_argmax(p_m, p_arg, p_s);
        warp_online_softmax(q_m, q_s);
        if (lane == 0) {
            s_pm[wid] = p_m;
            s_ps[wid] = p_s;
            s_idx[wid] = p_arg;
            s_qm[wid] = q_m;
            s_qs[wid] = q_s;
        }
        __syncthreads();

        if (wid == 0) {
            float pm = (lane < kVerifyMaxWarps) ? s_pm[lane] : -FLT_MAX;
            float ps = (lane < kVerifyMaxWarps) ? s_ps[lane] : 0.0f;
            int64_t pa = (lane < kVerifyMaxWarps) ? s_idx[lane] : INT64_MAX;
            float qm = (lane < kVerifyMaxWarps) ? s_qm[lane] : -FLT_MAX;
            float qs = (lane < kVerifyMaxWarps) ? s_qs[lane] : 0.0f;
            warp_online_softmax_argmax(pm, pa, ps);
            warp_online_softmax(qm, qs);
            if (lane == 0) {
                s_p_max = pm;
                s_p_argmax = pa;
                s_p_sum = fmaxf(ps, 1e-30f);
                s_q_max = qm;
                s_q_sum = fmaxf(qs, 1e-30f);
            }
        }
        __syncthreads();
        float pm_g = s_p_max;
        float qm_g = s_q_max;

        // Thread 0 performs exact acceptance test u < min(1, p(d) / q(d)).
        if (threadIdx.x == 0) {
            int64_t d_tok = static_cast<int64_t>(id_row[j]);
            int accept = 0;
            if (d_tok >= 0 && d_tok < V) {
                float p_d = expf(load_scaled_f32<TargetT>(t_row, d_tok, inv_temp) - pm_g) / s_p_sum;
                float q_d = expf(load_scaled_f32<DraftT>(q_row, d_tok, inv_temp) - qm_g) / s_q_sum;
                float ratio = (q_d > 0.0f) ? fminf(1.0f, p_d / q_d) : 1.0f;
                float u = philox_uniform(
                    seed, step, static_cast<uint32_t>(b), static_cast<uint32_t>(j), 0U);
                if (u < ratio) {
                    accept = 1;
                    o_row[j] = d_tok;
                }
            }
            s_accepted = accept;
        }
        __syncthreads();

        if (s_accepted) {
            n_acc += 1;
            continue;
        }

        // Rejected at position j: sample exact residual (p - q)_+ via Gumbel-max trick:
        // argmax_i [ log(max(p_i - q_i, 0)) - log(-log(u_i)) ] == exact categorical draw.
        float inv_ps = 1.0f / s_p_sum;
        float inv_qs = 1.0f / s_q_sum;
        float best_score = -FLT_MAX;
        int64_t best_tok = 0;

        for (int64_t i = static_cast<int64_t>(threadIdx.x) * 4; i < v_vec; i += kVerifyThreads * 4) {
            float pv4[4];
            float qv4[4];
            load_vec4_f32<TargetT>(t_row, i, pv4);
            load_vec4_f32<DraftT>(q_row, i, qv4);
            float d0 = expf(scale_f32(pv4[0], inv_temp) - pm_g) * inv_ps -
                       expf(scale_f32(qv4[0], inv_temp) - qm_g) * inv_qs;
            float d1 = expf(scale_f32(pv4[1], inv_temp) - pm_g) * inv_ps -
                       expf(scale_f32(qv4[1], inv_temp) - qm_g) * inv_qs;
            float d2 = expf(scale_f32(pv4[2], inv_temp) - pm_g) * inv_ps -
                       expf(scale_f32(qv4[2], inv_temp) - qm_g) * inv_qs;
            float d3 = expf(scale_f32(pv4[3], inv_temp) - pm_g) * inv_ps -
                       expf(scale_f32(qv4[3], inv_temp) - qm_g) * inv_qs;
            if (d0 > 0.0f || d1 > 0.0f || d2 > 0.0f || d3 > 0.0f) {
                uint4 r4 = philox_u32x4(
                    seed, step, static_cast<uint32_t>(b), static_cast<uint32_t>(j),
                    static_cast<uint32_t>((i >> 2) + 1));
                const float diffs[4] = {d0, d1, d2, d3};
                const uint32_t rbits[4] = {r4.x, r4.y, r4.z, r4.w};
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (diffs[e] > 0.0f) {
                        float u = philox_bits_to_uniform(rbits[e]);
                        float score = logf(diffs[e]) - logf(-logf(u));
                        int64_t idx = i + e;
                        if (score > best_score || (score == best_score && idx < best_tok)) {
                            best_score = score;
                            best_tok = idx;
                        }
                    }
                }
            }
        }
        for (int64_t i = v_vec + static_cast<int64_t>(threadIdx.x); i < V; i += kVerifyThreads) {
            float pi = expf(load_scaled_f32<TargetT>(t_row, i, inv_temp) - pm_g) * inv_ps;
            float qi = expf(load_scaled_f32<DraftT>(q_row, i, inv_temp) - qm_g) * inv_qs;
            float diff = pi - qi;
            if (diff > 0.0f) {
                float u = philox_uniform(
                    seed, step, static_cast<uint32_t>(b), static_cast<uint32_t>(j),
                    static_cast<uint32_t>(i + 1));
                float score = logf(diff) - logf(-logf(u));
                if (score > best_score || (score == best_score && i < best_tok)) {
                    best_score = score;
                    best_tok = i;
                }
            }
        }
        warp_argmax(best_score, best_tok);
        if (lane == 0) {
            s_pm[wid] = best_score;
            s_idx[wid] = best_tok;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < kVerifyMaxWarps) ? s_pm[lane] : -FLT_MAX;
            int64_t bi = (lane < kVerifyMaxWarps) ? s_idx[lane] : INT64_MAX;
            warp_argmax(bv, bi);
            if (lane == 0) {
                // Fallback to argmax of p_j if p == q everywhere numerically.
                int64_t final_tok = (bv > -FLT_MAX * 0.5f) ? bi : s_p_argmax;
                o_row[j] = final_tok;
                out_n_accepted[b] = n_acc;
                out_next_token[b] = final_tok;
                seq_lens[b] += (1 + n_acc);
            }
        }
        return;
    }

    // All K drafts accepted: sample bonus token from target_logits[b, K] via 4-way Philox Gumbel-max.
    const TargetT* bonus_row = t_base + K * V;
    float best_score = -FLT_MAX;
    int64_t best_tok = 0;
    const bool b_vec_ok = is_vec4_aligned<TargetT>(bonus_row);
    const int64_t bv_vec = b_vec_ok ? (V & ~3LL) : 0LL;

    for (int64_t i = static_cast<int64_t>(threadIdx.x) * 4; i < bv_vec; i += kVerifyThreads * 4) {
        float lv4[4];
        load_vec4_f32<TargetT>(bonus_row, i, lv4);
        uint4 r4 = philox_u32x4(
            seed, step, static_cast<uint32_t>(b), static_cast<uint32_t>(K),
            static_cast<uint32_t>((i >> 2) + 1));
        const uint32_t rbits[4] = {r4.x, r4.y, r4.z, r4.w};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float lg = scale_f32(lv4[e], inv_temp);
            float u = philox_bits_to_uniform(rbits[e]);
            float score = lg - logf(-logf(u));
            int64_t idx = i + e;
            if (score > best_score || (score == best_score && idx < best_tok)) {
                best_score = score;
                best_tok = idx;
            }
        }
    }
    for (int64_t i = bv_vec + static_cast<int64_t>(threadIdx.x); i < V; i += kVerifyThreads) {
        float lg = load_scaled_f32<TargetT>(bonus_row, i, inv_temp);
        float u = philox_uniform(
            seed, step, static_cast<uint32_t>(b), static_cast<uint32_t>(K),
            static_cast<uint32_t>(i + 1));
        float score = lg - logf(-logf(u));
        if (score > best_score || (score == best_score && i < best_tok)) {
            best_score = score;
            best_tok = i;
        }
    }
    warp_argmax(best_score, best_tok);
    if (lane == 0) {
        s_pm[wid] = best_score;
        s_idx[wid] = best_tok;
    }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < kVerifyMaxWarps) ? s_pm[lane] : -FLT_MAX;
        int64_t bi = (lane < kVerifyMaxWarps) ? s_idx[lane] : INT64_MAX;
        warp_argmax(bv, bi);
        if (lane == 0) {
            o_row[K] = bi;
            out_n_accepted[b] = n_acc;
            out_next_token[b] = bi;
            seq_lens[b] += (1 + n_acc);
        }
    }
}

// Kernel 3: Zero-host-sync GPU Top-P / Min-P / Temperature sampler (one CTA per batch slot b).
// Supports greedy (temperature <= 0), pure temperature, min_p-only, and exact radix-32 top_p + min_p
// nucleus filtering with Philox-4x32 Gumbel-max categorical sampling.
// Reads step_counter[0] without mutating it; increment_step_counter_kernel runs afterwards.
template <typename T>
__global__ void __launch_bounds__(kBlockThreads) gpu_sample_top_p_min_p_kernel(
    const T* __restrict__ logits,
    float temperature,
    float top_p,
    float min_p,
    uint64_t seed,
    const int64_t* __restrict__ step_counter,
    int64_t* __restrict__ out_tokens,
    int64_t B,
    int64_t V) {
    int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= B) return;

    int lane = threadIdx.x & (kWarpSize - 1);
    int wid = threadIdx.x >> 5;
    const T* row_ptr = logits + b * V;

    __shared__ float s_val[kMaxWarps];
    __shared__ int64_t s_idx[kMaxWarps];
    __shared__ float s_max_val;
    __shared__ int64_t s_argmax_idx;
    __shared__ float s_inv_z_min;
    __shared__ uint64_t s_step;
    __shared__ float s_warp_bins[kMaxWarps][32];
    __shared__ float s_bin[32];
    __shared__ uint32_t s_prefix;
    __shared__ float s_mass_above;
    __shared__ int s_warp_counts[kMaxWarps];

    // Fast path 1: Greedy argmax (temperature <= 0).
    if (temperature <= 0.0f) {
        float best_v = -FLT_MAX;
        int64_t best_i = 0;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
            float v = load_sanitized_f32<T>(row_ptr, i);
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        warp_argmax(best_v, best_i);
        if (lane == 0) {
            s_val[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < kMaxWarps) ? s_val[lane] : -FLT_MAX;
            int64_t bi = (lane < kMaxWarps) ? s_idx[lane] : INT64_MAX;
            warp_argmax(bv, bi);
            if (lane == 0) {
                out_tokens[b] = bi;
            }
        }
        return;
    }

    if (threadIdx.x == 0) {
        s_step = static_cast<uint64_t>(step_counter[0]);
    }
    __syncthreads();
    uint64_t step = s_step;
    float inv_temp = 1.0f / temperature;

    // Fast path 2: Pure temperature sampling (no min_p, no top_p truncation).
    if (min_p <= 0.0f && top_p >= 1.0f) {
        float best_score = -FLT_MAX;
        int64_t best_tok = 0;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
            float lg = load_scaled_f32<T>(row_ptr, i, inv_temp);
            float u = philox_uniform(
                seed, step, static_cast<uint32_t>(b), 0U, static_cast<uint32_t>(i + 1));
            float gumbel = -logf(-logf(u));
            float score = lg + gumbel;
            if (score > best_score || (score == best_score && i < best_tok)) {
                best_score = score;
                best_tok = i;
            }
        }
        warp_argmax(best_score, best_tok);
        if (lane == 0) {
            s_val[wid] = best_score;
            s_idx[wid] = best_tok;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < kMaxWarps) ? s_val[lane] : -FLT_MAX;
            int64_t bi = (lane < kMaxWarps) ? s_idx[lane] : INT64_MAX;
            warp_argmax(bv, bi);
            if (lane == 0) {
                out_tokens[b] = bi;
            }
        }
        return;
    }

    // Pass 1: find max scaled logit and argmax index.
    float max_v = -FLT_MAX;
    int64_t max_i = 0;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
        float v = load_scaled_f32<T>(row_ptr, i, inv_temp);
        if (v > max_v || (v == max_v && i < max_i)) {
            max_v = v;
            max_i = i;
        }
    }
    warp_argmax(max_v, max_i);
    if (lane == 0) {
        s_val[wid] = max_v;
        s_idx[wid] = max_i;
    }
    __syncthreads();
    if (wid == 0) {
        float mv = (lane < kMaxWarps) ? s_val[lane] : -FLT_MAX;
        int64_t mi = (lane < kMaxWarps) ? s_idx[lane] : INT64_MAX;
        warp_argmax(mv, mi);
        if (lane == 0) {
            s_max_val = mv;
            s_argmax_idx = mi;
        }
    }
    __syncthreads();
    float max_g = s_max_val;
    int64_t argmax_g = s_argmax_idx;

    // Fast path 3: Min-P only (top_p >= 1.0).
    // p_i >= min_p * p_max <==> exp(l_i - max_g) >= min_p.
    if (top_p >= 1.0f) {
        float best_score = -FLT_MAX;
        int64_t best_tok = argmax_g;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
            float lg = load_scaled_f32<T>(row_ptr, i, inv_temp);
            float e = expf(lg - max_g);
            if (i == argmax_g || e >= min_p) {
                float u = philox_uniform(
                    seed, step, static_cast<uint32_t>(b), 0U, static_cast<uint32_t>(i + 1));
                float gumbel = -logf(-logf(u));
                float score = lg + gumbel;
                if (score > best_score || (score == best_score && i < best_tok)) {
                    best_score = score;
                    best_tok = i;
                }
            }
        }
        warp_argmax(best_score, best_tok);
        if (lane == 0) {
            s_val[wid] = best_score;
            s_idx[wid] = best_tok;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < kMaxWarps) ? s_val[lane] : -FLT_MAX;
            int64_t bi = (lane < kMaxWarps) ? s_idx[lane] : INT64_MAX;
            warp_argmax(bv, bi);
            if (lane == 0) {
                out_tokens[b] = (bv > -FLT_MAX * 0.5f) ? bi : argmax_g;
            }
        }
        return;
    }

    // General exact path: Min-P (if > 0) followed by exact nucleus Top-P (< 1.0).
    // Pass 2: compute post-min_p normalization denominator z_min.
    float z_sum = 0.0f;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
        float lg = load_scaled_f32<T>(row_ptr, i, inv_temp);
        float e = expf(lg - max_g);
        if (i == argmax_g || min_p <= 0.0f || e >= min_p) {
            z_sum += e;
        }
    }
    z_sum = warp_sum(z_sum);
    if (lane == 0) {
        s_val[wid] = z_sum;
    }
    __syncthreads();
    if (wid == 0) {
        float zs = (lane < kMaxWarps) ? s_val[lane] : 0.0f;
        zs = warp_sum(zs);
        if (lane == 0) {
            s_inv_z_min = 1.0f / fmaxf(zs, 1e-30f);
        }
    }
    __syncthreads();
    float inv_z_min = s_inv_z_min;

    // Early exit: if top-1 token alone covers top_p (p_max = 1.0 * inv_z_min >= top_p),
    // the exact nucleus is strictly {argmax_g}.
    if (inv_z_min >= top_p) {
        if (threadIdx.x == 0) {
            out_tokens[b] = argmax_g;
        }
        return;
    }

    // 6-pass 32-bin MSB-first radix selection over IEEE-754 bits [29..0] of p_i in [0, 1].
    // Determines exact FP32 threshold tau_bits such that:
    //   sum_{key > tau_bits} p_i < top_p <= sum_{key >= tau_bits} p_i.
    if (threadIdx.x == 0) {
        s_prefix = 0U;
        s_mass_above = 0.0f;
    }
    __syncthreads();

    for (int pass = 0; pass < 6; ++pass) {
        int shift = 25 - 5 * pass;
        uint32_t upper_mask = (pass == 0) ? 0U : (~((1U << (shift + 5)) - 1U));
        uint32_t prefix = s_prefix;

        // Clear per-warp 32-bin histogram (256 threads == 8 warps x 32 lanes).
        s_warp_bins[wid][lane] = 0.0f;
        __syncthreads();

        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
            float lg = load_scaled_f32<T>(row_ptr, i, inv_temp);
            float p_i = compute_filtered_prob(lg, i, argmax_g, max_g, min_p, inv_z_min);
            if (p_i > 0.0f) {
                uint32_t k = __float_as_uint(p_i);
                if ((k & upper_mask) == prefix) {
                    uint32_t bin = (k >> shift) & 31U;
                    atomicAdd(&s_warp_bins[wid][bin], p_i);
                }
            }
        }
        __syncthreads();

        if (wid == 0) {
            float bsum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kMaxWarps; ++w) {
                bsum += s_warp_bins[w][lane];
            }
            s_bin[lane] = bsum;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float running = s_mass_above;
            uint32_t chosen_bin = 0U;
            float new_mass_above = running;
            bool found = false;
            for (int bin = 31; bin >= 0; --bin) {
                float bm = s_bin[bin];
                if (running + bm >= top_p) {
                    chosen_bin = static_cast<uint32_t>(bin);
                    new_mass_above = running;
                    found = true;
                    break;
                }
                running += bm;
            }
            if (!found) {
                chosen_bin = 0U;
                new_mass_above = running;
            }
            s_prefix = prefix | (chosen_bin << shift);
            s_mass_above = new_mass_above;
        }
        __syncthreads();
    }

    uint32_t tau_bits = s_prefix;
    float mass_above = s_mass_above;
    float tau = __uint_as_float(tau_bits);
    int64_t keep_eq = 0;
    if (tau_bits > 0U && tau > 0.0f) {
        float rem = top_p - mass_above;
        if (rem > 0.0f) {
            int64_t k = static_cast<int64_t>(ceilf(rem / tau));
            keep_eq = (k < 1) ? 1 : k;
        }
    }

    // Final chunked pass: exact tie-breaking rank scan for key == tau_bits + Gumbel-max sampling.
    float best_score = -FLT_MAX;
    int64_t best_tok = argmax_g;
    int64_t eq_seen = 0;
    for (int64_t base = 0; base < V; base += kBlockThreads) {
        int64_t i = base + static_cast<int64_t>(threadIdx.x);
        float lg = -1e30f;
        uint32_t k = 0U;
        bool has_pos_p = false;
        if (i < V) {
            lg = load_scaled_f32<T>(row_ptr, i, inv_temp);
            float p_i = compute_filtered_prob(lg, i, argmax_g, max_g, min_p, inv_z_min);
            if (p_i > 0.0f) {
                k = __float_as_uint(p_i);
                has_pos_p = true;
            }
        }
        bool is_eq = has_pos_p && (tau_bits > 0U) && (k == tau_bits);
        uint32_t warp_mask = __ballot_sync(0xFFFFFFFFU, is_eq);
        uint32_t lane_mask_lt = (1U << lane) - 1U;
        int warp_excl = __popc(warp_mask & lane_mask_lt);
        int warp_total = __popc(warp_mask);
        if (lane == 0) {
            s_warp_counts[wid] = warp_total;
        }
        __syncthreads();

        int warp_offset = 0;
        #pragma unroll
        for (int w = 0; w < kMaxWarps; ++w) {
            if (w < wid) {
                warp_offset += s_warp_counts[w];
            }
        }
        int block_total = 0;
        #pragma unroll
        for (int w = 0; w < kMaxWarps; ++w) {
            block_total += s_warp_counts[w];
        }
        int64_t eq_rank = eq_seen + static_cast<int64_t>(warp_offset + warp_excl);
        eq_seen += static_cast<int64_t>(block_total);
        __syncthreads();

        if (has_pos_p && (k > tau_bits || (is_eq && eq_rank < keep_eq))) {
            float u = philox_uniform(
                seed, step, static_cast<uint32_t>(b), 0U, static_cast<uint32_t>(i + 1));
            float gumbel = -logf(-logf(u));
            float score = lg + gumbel;
            if (score > best_score || (score == best_score && i < best_tok)) {
                best_score = score;
                best_tok = i;
            }
        }
    }

    warp_argmax(best_score, best_tok);
    if (lane == 0) {
        s_val[wid] = best_score;
        s_idx[wid] = best_tok;
    }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < kMaxWarps) ? s_val[lane] : -FLT_MAX;
        int64_t bi = (lane < kMaxWarps) ? s_idx[lane] : INT64_MAX;
        warp_argmax(bv, bi);
        if (lane == 0) {
            out_tokens[b] = (bv > -FLT_MAX * 0.5f) ? bi : argmax_g;
        }
    }
}

// Kernel 4: Fused 1-pass softcap + Philox Gumbel-max argmax sampler (one CTA per batch row).
// Zero temporary memory allocations, supports strided [B, V] rows and optional GPU inv_temp tensor
// so stochastic drafting runs 100% inside a single CUDA Graph for any temperature > 0.
template <typename InT, typename OutT>
__global__ void __launch_bounds__(kVerifyThreads) softcap_gumbel_sample_kernel(
    const InT* __restrict__ logits_in,
    int64_t in_row_stride,
    float softcap,
    float inv_cap,
    float inv_temp_scalar,
    const float* __restrict__ inv_temp_gpu,
    uint64_t seed,
    const int64_t* __restrict__ step_counter,
    int64_t* __restrict__ out_tokens,
    int64_t out_tok_stride,
    OutT* __restrict__ out_softcapped_logits,
    int64_t out_row_stride,
    int64_t B,
    int64_t V) {
    int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= B) return;

    __shared__ uint64_t s_step;
    __shared__ float s_inv_temp;
    __shared__ float s_val[kVerifyMaxWarps];
    __shared__ int64_t s_idx[kVerifyMaxWarps];

    if (threadIdx.x == 0) {
        s_step = static_cast<uint64_t>(step_counter[0]);
        s_inv_temp = (inv_temp_gpu != nullptr) ? inv_temp_gpu[0] : inv_temp_scalar;
    }
    __syncthreads();

    const uint64_t step = s_step;
    const float inv_temp = s_inv_temp;
    const bool do_softcap = (softcap > 0.0f);

    const InT* in_row = logits_in + b * in_row_stride;
    OutT* out_row = out_softcapped_logits + b * out_row_stride;

    auto apply_softcap = [&](float x) -> float {
        if (isnan(x)) return 0.0f;
        if (do_softcap) {
            return softcap * tanhf(x * inv_cap);
        }
        return x;
    };

    float best_score = -FLT_MAX;
    int64_t best_tok = 0;
    int64_t v_done = 0;

    if constexpr (std::is_same<InT, at::BFloat16>::value && std::is_same<OutT, at::BFloat16>::value) {
        const bool vec8_ok =
            ((reinterpret_cast<uintptr_t>(in_row) & 15U) == 0U) &&
            ((reinterpret_cast<uintptr_t>(out_row) & 15U) == 0U);
        if (vec8_ok) {
            const int64_t v8 = V >> 3;
            const uint4* in_u4 = reinterpret_cast<const uint4*>(in_row);
            uint4* out_u4 = reinterpret_cast<uint4*>(out_row);
            for (int64_t iv = static_cast<int64_t>(threadIdx.x); iv < v8; iv += kVerifyThreads) {
                const uint4 raw = in_u4[iv];
                const float2 f0 = bf16x2_to_f2(raw.x);
                const float2 f1 = bf16x2_to_f2(raw.y);
                const float2 f2 = bf16x2_to_f2(raw.z);
                const float2 f3 = bf16x2_to_f2(raw.w);

                uint4 packed;
                packed.x = f2_to_bf16x2_u32(apply_softcap(f0.x), apply_softcap(f0.y));
                packed.y = f2_to_bf16x2_u32(apply_softcap(f1.x), apply_softcap(f1.y));
                packed.z = f2_to_bf16x2_u32(apply_softcap(f2.x), apply_softcap(f2.y));
                packed.w = f2_to_bf16x2_u32(apply_softcap(f3.x), apply_softcap(f3.y));
                out_u4[iv] = packed;

                // Use exact stored BF16 values so draft q matches verification bit-for-bit.
                const float2 r0 = bf16x2_to_f2(packed.x);
                const float2 r1 = bf16x2_to_f2(packed.y);
                const float2 r2 = bf16x2_to_f2(packed.z);
                const float2 r3 = bf16x2_to_f2(packed.w);
                const float stored[8] = {r0.x, r0.y, r1.x, r1.y, r2.x, r2.y, r3.x, r3.y};

                const int64_t base_i = iv << 3;
                const uint4 p_lo = philox_u32x4(
                    seed, step, static_cast<uint32_t>(b), 0U,
                    static_cast<uint32_t>((base_i >> 2) + 1));
                const uint4 p_hi = philox_u32x4(
                    seed, step, static_cast<uint32_t>(b), 0U,
                    static_cast<uint32_t>((base_i >> 2) + 2));
                const uint32_t rbits[8] = {
                    p_lo.x, p_lo.y, p_lo.z, p_lo.w,
                    p_hi.x, p_hi.y, p_hi.z, p_hi.w};
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float u = philox_bits_to_uniform(rbits[e]);
                    float score = scale_f32(stored[e], inv_temp) - logf(-logf(u));
                    int64_t idx = base_i + e;
                    if (score > best_score || (score == best_score && idx < best_tok)) {
                        best_score = score;
                        best_tok = idx;
                    }
                }
            }
            v_done = v8 << 3;
        }
    } else if constexpr (std::is_same<InT, float>::value && std::is_same<OutT, float>::value) {
        const bool vec4_ok =
            ((reinterpret_cast<uintptr_t>(in_row) & 15U) == 0U) &&
            ((reinterpret_cast<uintptr_t>(out_row) & 15U) == 0U);
        if (vec4_ok) {
            const int64_t v4 = V >> 2;
            const float4* in_f4 = reinterpret_cast<const float4*>(in_row);
            float4* out_f4 = reinterpret_cast<float4*>(out_row);
            for (int64_t iv = static_cast<int64_t>(threadIdx.x); iv < v4; iv += kVerifyThreads) {
                const float4 raw = in_f4[iv];
                const float s0 = apply_softcap(raw.x);
                const float s1 = apply_softcap(raw.y);
                const float s2 = apply_softcap(raw.z);
                const float s3 = apply_softcap(raw.w);
                out_f4[iv] = make_float4(s0, s1, s2, s3);

                const int64_t base_i = iv << 2;
                const uint4 r4 = philox_u32x4(
                    seed, step, static_cast<uint32_t>(b), 0U,
                    static_cast<uint32_t>(iv + 1));
                const float stored[4] = {s0, s1, s2, s3};
                const uint32_t rbits[4] = {r4.x, r4.y, r4.z, r4.w};
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float u = philox_bits_to_uniform(rbits[e]);
                    float score = scale_f32(stored[e], inv_temp) - logf(-logf(u));
                    int64_t idx = base_i + e;
                    if (score > best_score || (score == best_score && idx < best_tok)) {
                        best_score = score;
                        best_tok = idx;
                    }
                }
            }
            v_done = v4 << 2;
        }
    }

    for (int64_t i = v_done + static_cast<int64_t>(threadIdx.x); i < V; i += kVerifyThreads) {
        float sc = apply_softcap(load_as_f32<InT>(in_row, i));
        float stored = store_and_round_f32<OutT>(out_row, i, sc);
        float u = philox_uniform(
            seed, step, static_cast<uint32_t>(b), 0U, static_cast<uint32_t>(i + 1));
        float score = scale_f32(stored, inv_temp) - logf(-logf(u));
        if (score > best_score || (score == best_score && i < best_tok)) {
            best_score = score;
            best_tok = i;
        }
    }

    warp_argmax(best_score, best_tok);
    int lane = threadIdx.x & (kWarpSize - 1);
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[wid] = best_score;
        s_idx[wid] = best_tok;
    }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < kVerifyMaxWarps) ? s_val[lane] : -FLT_MAX;
        int64_t bi = (lane < kVerifyMaxWarps) ? s_idx[lane] : INT64_MAX;
        warp_argmax(bv, bi);
        if (lane == 0) {
            out_tokens[b * out_tok_stride] = bi;
        }
    }
}

}  // namespace

void mate_cuda_spec_verify_greedy(
    torch::Tensor target_logits,
    torch::Tensor draft_ids,
    torch::Tensor seq_lens,
    torch::Tensor out_tokens,
    torch::Tensor out_n_accepted,
    torch::Tensor out_next_token,
    c10::optional<torch::Tensor> scratch_argmax) {
    TORCH_CHECK(target_logits.is_cuda(), "target_logits must be CUDA");
    TORCH_CHECK(target_logits.dim() == 3, "target_logits must be [B, K+1, V]");
    TORCH_CHECK(draft_ids.is_cuda() && draft_ids.dim() == 2, "draft_ids must be CUDA [B, K]");
    TORCH_CHECK(seq_lens.is_cuda() && seq_lens.scalar_type() == torch::kInt32 && seq_lens.is_contiguous(),
                "seq_lens must be contiguous int32 CUDA tensor");
    TORCH_CHECK(out_tokens.is_cuda() && out_tokens.scalar_type() == torch::kInt64 && out_tokens.is_contiguous(),
                "out_tokens must be contiguous int64 CUDA tensor");
    TORCH_CHECK(out_n_accepted.is_cuda() && out_n_accepted.scalar_type() == torch::kInt32 && out_n_accepted.is_contiguous(),
                "out_n_accepted must be contiguous int32 CUDA tensor");
    TORCH_CHECK(out_next_token.is_cuda() && out_next_token.scalar_type() == torch::kInt64 && out_next_token.is_contiguous(),
                "out_next_token must be contiguous int64 CUDA tensor");
    const int64_t B = target_logits.size(0);
    const int64_t Kp1 = target_logits.size(1);
    const int64_t V = target_logits.size(2);
    const int64_t K = draft_ids.size(1);
    TORCH_CHECK(V > 0, "vocab size V must be > 0");
    TORCH_CHECK(draft_ids.size(0) == B, "draft_ids batch mismatch");
    TORCH_CHECK(Kp1 == K + 1, "target_logits dim 1 must equal draft_ids dim 1 + 1");
    TORCH_CHECK(seq_lens.numel() >= B && out_n_accepted.numel() >= B && out_next_token.numel() >= B,
                "output/seq_lens tensor too small for batch B");
    TORCH_CHECK(out_tokens.numel() >= B * Kp1, "out_tokens too small for B * (K + 1)");

    if (B == 0) return;

    c10::cuda::CUDAGuard guard(target_logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto lg_c = target_logits.contiguous();
    auto d_c = draft_ids.contiguous();
    torch::Tensor row_argmax;
    if (scratch_argmax.has_value() && scratch_argmax->defined()) {
        row_argmax = *scratch_argmax;
        TORCH_CHECK(
            row_argmax.is_cuda() && row_argmax.scalar_type() == torch::kInt64 &&
                row_argmax.is_contiguous() && row_argmax.numel() >= B * Kp1,
            "scratch_argmax must be contiguous int64 CUDA tensor of size >= B * (K + 1)");
    } else {
        row_argmax = torch::empty(
            {B * Kp1},
            torch::TensorOptions().dtype(torch::kInt64).device(target_logits.device()));
    }

    dim3 grid_arg(static_cast<unsigned int>(B * Kp1));
    dim3 block_arg(kVerifyThreads);

    if (lg_c.scalar_type() == torch::kFloat32) {
        spec_row_argmax_kernel<float><<<grid_arg, block_arg, 0, stream>>>(
            lg_c.data_ptr<float>(), row_argmax.data_ptr<int64_t>(), B, Kp1, V);
    } else if (lg_c.scalar_type() == torch::kBFloat16) {
        spec_row_argmax_kernel<at::BFloat16><<<grid_arg, block_arg, 0, stream>>>(
            lg_c.data_ptr<at::BFloat16>(), row_argmax.data_ptr<int64_t>(), B, Kp1, V);
    } else if (lg_c.scalar_type() == torch::kFloat16) {
        spec_row_argmax_kernel<at::Half><<<grid_arg, block_arg, 0, stream>>>(
            lg_c.data_ptr<at::Half>(), row_argmax.data_ptr<int64_t>(), B, Kp1, V);
    } else {
        TORCH_CHECK(false, "unsupported target_logits dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    dim3 grid_acc(static_cast<unsigned int>((B + 127) / 128));
    dim3 block_acc(128);
    if (d_c.scalar_type() == torch::kInt64) {
        spec_greedy_accept_kernel<int64_t><<<grid_acc, block_acc, 0, stream>>>(
            row_argmax.data_ptr<int64_t>(), d_c.data_ptr<int64_t>(),
            seq_lens.data_ptr<int32_t>(), out_tokens.data_ptr<int64_t>(),
            out_n_accepted.data_ptr<int32_t>(), out_next_token.data_ptr<int64_t>(), B, K);
    } else if (d_c.scalar_type() == torch::kInt32) {
        spec_greedy_accept_kernel<int32_t><<<grid_acc, block_acc, 0, stream>>>(
            row_argmax.data_ptr<int64_t>(), d_c.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(), out_tokens.data_ptr<int64_t>(),
            out_n_accepted.data_ptr<int32_t>(), out_next_token.data_ptr<int64_t>(), B, K);
    } else {
        TORCH_CHECK(false, "draft_ids must be int32 or int64");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_spec_verify_stochastic(
    torch::Tensor target_logits,
    torch::Tensor draft_logits,
    torch::Tensor draft_ids,
    torch::Tensor seq_lens,
    double temperature,
    int64_t seed,
    torch::Tensor step_counter,
    torch::Tensor out_tokens,
    torch::Tensor out_n_accepted,
    torch::Tensor out_next_token) {
    TORCH_CHECK(target_logits.is_cuda() && draft_logits.is_cuda(), "logits must be CUDA");
    TORCH_CHECK(target_logits.dim() == 3 && draft_logits.dim() == 3, "logits must be 3D");
    TORCH_CHECK(draft_ids.is_cuda() && draft_ids.dim() == 2, "draft_ids must be CUDA [B, K]");
    TORCH_CHECK(seq_lens.is_cuda() && seq_lens.scalar_type() == torch::kInt32 && seq_lens.is_contiguous(),
                "seq_lens must be contiguous int32 CUDA tensor");
    TORCH_CHECK(step_counter.is_cuda() && step_counter.scalar_type() == torch::kInt64 &&
                    step_counter.numel() >= 1 && step_counter.is_contiguous(),
                "step_counter must be contiguous int64 CUDA tensor of size >= 1");
    TORCH_CHECK(out_tokens.is_cuda() && out_tokens.scalar_type() == torch::kInt64 && out_tokens.is_contiguous(),
                "out_tokens must be contiguous int64 CUDA tensor");
    TORCH_CHECK(out_n_accepted.is_cuda() && out_n_accepted.scalar_type() == torch::kInt32 && out_n_accepted.is_contiguous(),
                "out_n_accepted must be contiguous int32 CUDA tensor");
    TORCH_CHECK(out_next_token.is_cuda() && out_next_token.scalar_type() == torch::kInt64 && out_next_token.is_contiguous(),
                "out_next_token must be contiguous int64 CUDA tensor");
    TORCH_CHECK(temperature > 0.0, "temperature must be > 0");
    const int64_t B = target_logits.size(0);
    const int64_t Kp1 = target_logits.size(1);
    const int64_t V = target_logits.size(2);
    const int64_t K = draft_ids.size(1);
    TORCH_CHECK(V > 0, "vocab size V must be > 0");
    TORCH_CHECK(draft_logits.size(0) == B && draft_ids.size(0) == B, "batch size mismatch");
    TORCH_CHECK(Kp1 == K + 1 && draft_logits.size(1) == K && draft_logits.size(2) == V, "shape mismatch");
    TORCH_CHECK(seq_lens.numel() >= B && out_n_accepted.numel() >= B && out_next_token.numel() >= B,
                "output/seq_lens tensor too small for batch B");
    TORCH_CHECK(out_tokens.numel() >= B * Kp1, "out_tokens too small for B * (K + 1)");

    c10::cuda::CUDAGuard guard(target_logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (B > 0) {
        auto t_c = target_logits.contiguous();
        auto q_c = draft_logits.contiguous();
        auto d_c = draft_ids.contiguous();
        float inv_temp = static_cast<float>(1.0 / temperature);
        uint64_t seed_u64 = static_cast<uint64_t>(seed);

        dim3 grid(static_cast<unsigned int>(B));
        dim3 block(kVerifyThreads);

        auto launch_with_id = [&](auto t_tag, auto q_tag) {
            using TargetT = decltype(t_tag);
            using DraftT = decltype(q_tag);
            if (d_c.scalar_type() == torch::kInt64) {
                spec_stochastic_verify_kernel<TargetT, DraftT, int64_t><<<grid, block, 0, stream>>>(
                    t_c.data_ptr<TargetT>(), q_c.data_ptr<DraftT>(), d_c.data_ptr<int64_t>(),
                    seq_lens.data_ptr<int32_t>(), inv_temp, seed_u64,
                    step_counter.data_ptr<int64_t>(), out_tokens.data_ptr<int64_t>(),
                    out_n_accepted.data_ptr<int32_t>(), out_next_token.data_ptr<int64_t>(), B, K, V);
            } else if (d_c.scalar_type() == torch::kInt32) {
                spec_stochastic_verify_kernel<TargetT, DraftT, int32_t><<<grid, block, 0, stream>>>(
                    t_c.data_ptr<TargetT>(), q_c.data_ptr<DraftT>(), d_c.data_ptr<int32_t>(),
                    seq_lens.data_ptr<int32_t>(), inv_temp, seed_u64,
                    step_counter.data_ptr<int64_t>(), out_tokens.data_ptr<int64_t>(),
                    out_n_accepted.data_ptr<int32_t>(), out_next_token.data_ptr<int64_t>(), B, K, V);
            } else {
                TORCH_CHECK(false, "draft_ids must be int32 or int64");
            }
        };

        auto dispatch_draft = [&](auto t_tag) {
            if (q_c.scalar_type() == torch::kFloat32) {
                launch_with_id(t_tag, float{});
            } else if (q_c.scalar_type() == torch::kBFloat16) {
                launch_with_id(t_tag, at::BFloat16{});
            } else if (q_c.scalar_type() == torch::kFloat16) {
                launch_with_id(t_tag, at::Half{});
            } else {
                TORCH_CHECK(false, "unsupported draft_logits dtype");
            }
        };

        if (t_c.scalar_type() == torch::kFloat32) {
            dispatch_draft(float{});
        } else if (t_c.scalar_type() == torch::kBFloat16) {
            dispatch_draft(at::BFloat16{});
        } else if (t_c.scalar_type() == torch::kFloat16) {
            dispatch_draft(at::Half{});
        } else {
            TORCH_CHECK(false, "unsupported target_logits dtype");
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Increment step_counter[0] in a dedicated 1-thread epilogue after all B blocks complete.
    increment_step_counter_kernel<<<1, 1, 0, stream>>>(step_counter.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_gpu_sample_top_p_min_p(
    torch::Tensor logits,
    double temperature,
    double top_p,
    double min_p,
    int64_t seed,
    torch::Tensor step_counter,
    torch::Tensor out_tokens) {
    TORCH_CHECK(logits.is_cuda(), "logits must be CUDA");
    TORCH_CHECK(logits.dim() == 2, "logits must be [B, V]");
    TORCH_CHECK(step_counter.is_cuda() && step_counter.scalar_type() == torch::kInt64 &&
                    step_counter.numel() >= 1 && step_counter.is_contiguous(),
                "step_counter must be contiguous int64 CUDA tensor of size >= 1");
    TORCH_CHECK(out_tokens.is_cuda() && out_tokens.scalar_type() == torch::kInt64 &&
                    out_tokens.is_contiguous(),
                "out_tokens must be contiguous int64 CUDA tensor");
    TORCH_CHECK(top_p > 0.0 && top_p <= 1.0, "top_p must be in (0.0, 1.0]");
    TORCH_CHECK(min_p >= 0.0 && min_p <= 1.0, "min_p must be in [0.0, 1.0]");

    const int64_t B = logits.size(0);
    const int64_t V = logits.size(1);
    TORCH_CHECK(V > 0, "vocab size V must be > 0");
    TORCH_CHECK(out_tokens.numel() >= B, "out_tokens too small for batch B");

    c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (B > 0) {
        auto lg_c = logits.contiguous();
        float temp_f = static_cast<float>(temperature);
        float top_p_f = static_cast<float>(top_p);
        float min_p_f = static_cast<float>(min_p);
        uint64_t seed_u64 = static_cast<uint64_t>(seed);

        dim3 grid(static_cast<unsigned int>(B));
        dim3 block(kBlockThreads);

        if (lg_c.scalar_type() == torch::kFloat32) {
            gpu_sample_top_p_min_p_kernel<float><<<grid, block, 0, stream>>>(
                lg_c.data_ptr<float>(), temp_f, top_p_f, min_p_f, seed_u64,
                step_counter.data_ptr<int64_t>(), out_tokens.data_ptr<int64_t>(), B, V);
        } else if (lg_c.scalar_type() == torch::kBFloat16) {
            gpu_sample_top_p_min_p_kernel<at::BFloat16><<<grid, block, 0, stream>>>(
                lg_c.data_ptr<at::BFloat16>(), temp_f, top_p_f, min_p_f, seed_u64,
                step_counter.data_ptr<int64_t>(), out_tokens.data_ptr<int64_t>(), B, V);
        } else if (lg_c.scalar_type() == torch::kFloat16) {
            gpu_sample_top_p_min_p_kernel<at::Half><<<grid, block, 0, stream>>>(
                lg_c.data_ptr<at::Half>(), temp_f, top_p_f, min_p_f, seed_u64,
                step_counter.data_ptr<int64_t>(), out_tokens.data_ptr<int64_t>(), B, V);
        } else {
            TORCH_CHECK(false, "unsupported logits dtype");
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Increment step_counter[0] in a dedicated 1-thread epilogue after all B blocks complete.
    increment_step_counter_kernel<<<1, 1, 0, stream>>>(step_counter.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_softcap_gumbel_sample(
    torch::Tensor logits_in,
    double softcap,
    double temperature,
    int64_t seed,
    torch::Tensor step_counter,
    torch::Tensor out_tokens,
    torch::Tensor out_softcapped_logits,
    c10::optional<torch::Tensor> inv_temp_gpu_opt) {
    TORCH_CHECK(logits_in.is_cuda() && out_softcapped_logits.is_cuda(), "logits must be CUDA");
    TORCH_CHECK(logits_in.dim() == 2 && out_softcapped_logits.dim() == 2, "logits must be [B, V]");
    TORCH_CHECK(logits_in.stride(1) == 1 && out_softcapped_logits.stride(1) == 1,
                "logits inner dimension V must be contiguous (stride(1) == 1)");
    TORCH_CHECK(step_counter.is_cuda() && step_counter.scalar_type() == torch::kInt64 &&
                    step_counter.numel() >= 1 && step_counter.is_contiguous(),
                "step_counter must be contiguous int64 CUDA tensor of size >= 1");
    TORCH_CHECK(out_tokens.is_cuda() && out_tokens.scalar_type() == torch::kInt64 && out_tokens.dim() == 1,
                "out_tokens must be 1D int64 CUDA tensor");
    const int64_t B = logits_in.size(0);
    const int64_t V = logits_in.size(1);
    TORCH_CHECK(V > 0, "vocab size V must be > 0");
    TORCH_CHECK(out_softcapped_logits.size(0) == B && out_softcapped_logits.size(1) == V,
                "out_softcapped_logits shape mismatch");
    TORCH_CHECK(out_tokens.size(0) >= B, "out_tokens too small for batch B");

    const float* inv_temp_gpu_ptr = nullptr;
    if (inv_temp_gpu_opt.has_value() && inv_temp_gpu_opt->defined()) {
        const auto& itg = *inv_temp_gpu_opt;
        TORCH_CHECK(itg.is_cuda() && itg.scalar_type() == torch::kFloat32 &&
                        itg.numel() >= 1 && itg.is_contiguous(),
                    "inv_temp_gpu must be contiguous float32 CUDA tensor of size >= 1");
        inv_temp_gpu_ptr = itg.data_ptr<float>();
    } else {
        TORCH_CHECK(temperature > 0.0, "temperature must be > 0");
    }

    c10::cuda::CUDAGuard guard(logits_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (B > 0) {
        const float cap_f = static_cast<float>(softcap);
        const float inv_cap_f = (softcap > 0.0) ? static_cast<float>(1.0 / softcap) : 0.0f;
        const float inv_temp_f = (temperature > 0.0) ? static_cast<float>(1.0 / temperature) : 1.0f;
        const uint64_t seed_u64 = static_cast<uint64_t>(seed);
        const int64_t in_stride = logits_in.stride(0);
        const int64_t out_stride = out_softcapped_logits.stride(0);
        const int64_t tok_stride = out_tokens.stride(0);

        dim3 grid(static_cast<unsigned int>(B));
        dim3 block(kVerifyThreads);

        auto dispatch_out = [&](auto in_tag) {
            using InT = decltype(in_tag);
            if (out_softcapped_logits.scalar_type() == torch::kBFloat16) {
                softcap_gumbel_sample_kernel<InT, at::BFloat16><<<grid, block, 0, stream>>>(
                    logits_in.data_ptr<InT>(), in_stride, cap_f, inv_cap_f, inv_temp_f,
                    inv_temp_gpu_ptr, seed_u64, step_counter.data_ptr<int64_t>(),
                    out_tokens.data_ptr<int64_t>(), tok_stride,
                    out_softcapped_logits.data_ptr<at::BFloat16>(), out_stride, B, V);
            } else if (out_softcapped_logits.scalar_type() == torch::kFloat32) {
                softcap_gumbel_sample_kernel<InT, float><<<grid, block, 0, stream>>>(
                    logits_in.data_ptr<InT>(), in_stride, cap_f, inv_cap_f, inv_temp_f,
                    inv_temp_gpu_ptr, seed_u64, step_counter.data_ptr<int64_t>(),
                    out_tokens.data_ptr<int64_t>(), tok_stride,
                    out_softcapped_logits.data_ptr<float>(), out_stride, B, V);
            } else if (out_softcapped_logits.scalar_type() == torch::kFloat16) {
                softcap_gumbel_sample_kernel<InT, at::Half><<<grid, block, 0, stream>>>(
                    logits_in.data_ptr<InT>(), in_stride, cap_f, inv_cap_f, inv_temp_f,
                    inv_temp_gpu_ptr, seed_u64, step_counter.data_ptr<int64_t>(),
                    out_tokens.data_ptr<int64_t>(), tok_stride,
                    out_softcapped_logits.data_ptr<at::Half>(), out_stride, B, V);
            } else {
                TORCH_CHECK(false, "unsupported out_softcapped_logits dtype");
            }
        };

        if (logits_in.scalar_type() == torch::kBFloat16) {
            dispatch_out(at::BFloat16{});
        } else if (logits_in.scalar_type() == torch::kFloat32) {
            dispatch_out(float{});
        } else if (logits_in.scalar_type() == torch::kFloat16) {
            dispatch_out(at::Half{});
        } else {
            TORCH_CHECK(false, "unsupported logits_in dtype");
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Increment step_counter[0] in a dedicated 1-thread epilogue after all B blocks complete.
    increment_step_counter_kernel<<<1, 1, 0, stream>>>(step_counter.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// Fast C++ Rolling 64-bit Hash-Map Suffix Trie
// ---------------------------------------------------------------------------

uint64_t MateCppSuffixTrie::mix_token(int64_t tok) {
    uint64_t x = static_cast<uint64_t>(tok) + 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t MateCppSuffixTrie::make_key(uint64_t hash_val, int64_t len) {
    return hash_val ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL);
}

bool MateCppSuffixTrie::suffix_equals(int64_t end_a, int64_t end_b, int64_t len) const {
    if (end_a - len + 1 < 0 || end_b - len + 1 < 0) return false;
    for (int64_t off = 0; off < len; ++off) {
        if (history_[static_cast<size_t>(end_a - off)] !=
            history_[static_cast<size_t>(end_b - off)]) {
            return false;
        }
    }
    return true;
}

void MateCppSuffixTrie::reset() {
    history_.clear();
    table_.clear();
}

void MateCppSuffixTrie::observe(const std::vector<int64_t>& tokens) {
    if (tokens.empty()) return;
    history_.reserve(history_.size() + tokens.size());
    for (int64_t tok : tokens) {
        int64_t pos = static_cast<int64_t>(history_.size());
        history_.push_back(tok);
        int64_t max_l = std::min<int64_t>(pos + 1, kMaxIndexLen);
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int64_t len = 1; len <= max_l; ++len) {
            int64_t cur_tok = history_[static_cast<size_t>(pos - len + 1)];
            h = (h * 0x100000001B3ULL) ^ mix_token(cur_tok);
            uint64_t key = make_key(h, len);
            table_[key].push_back(pos);
        }
    }
}

void MateCppSuffixTrie::crop(int64_t new_len) {
    if (new_len < 0) new_len = 0;
    int64_t cur_len = static_cast<int64_t>(history_.size());
    if (new_len >= cur_len) return;

    while (static_cast<int64_t>(history_.size()) > new_len) {
        int64_t pos = static_cast<int64_t>(history_.size()) - 1;
        int64_t max_l = std::min<int64_t>(pos + 1, kMaxIndexLen);
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int64_t len = 1; len <= max_l; ++len) {
            int64_t cur_tok = history_[static_cast<size_t>(pos - len + 1)];
            h = (h * 0x100000001B3ULL) ^ mix_token(cur_tok);
            uint64_t key = make_key(h, len);
            auto it = table_.find(key);
            if (it != table_.end()) {
                auto& vec = it->second;
                if (!vec.empty() && vec.back() == pos) {
                    vec.pop_back();
                } else {
                    auto rit = std::find(vec.rbegin(), vec.rend(), pos);
                    if (rit != vec.rend()) {
                        vec.erase(std::next(rit).base());
                    }
                }
                if (vec.empty()) {
                    table_.erase(it);
                }
            }
        }
        history_.pop_back();
    }
}

std::vector<int64_t> MateCppSuffixTrie::propose(
    int64_t max_k,
    int64_t min_match_len,
    int64_t max_match_len) const {
    int64_t n = static_cast<int64_t>(history_.size());
    if (max_k <= 0 || n < 2) return {};

    int64_t min_len = std::max<int64_t>(1, min_match_len);
    int64_t max_len = std::min<int64_t>(max_match_len, n - 1);
    if (max_len < min_len) return {};

    int64_t idx_cap = std::min<int64_t>(max_len, kMaxIndexLen);
    uint64_t keys[kMaxIndexLen + 1];
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int64_t len = 1; len <= idx_cap; ++len) {
        int64_t cur_tok = history_[static_cast<size_t>(n - len)];
        h = (h * 0x100000001B3ULL) ^ mix_token(cur_tok);
        keys[len] = make_key(h, len);
    }

    int64_t end_cur = n - 1;

    // If caller allows matches longer than kMaxIndexLen, extend candidates anchored at kMaxIndexLen.
    if (max_len > kMaxIndexLen) {
        auto it = table_.find(keys[kMaxIndexLen]);
        if (it != table_.end()) {
            const auto& vec = it->second;
            int64_t best_len = kMaxIndexLen;
            int64_t best_pos = -1;
            int64_t checked = 0;
            for (auto rit = vec.rbegin(); rit != vec.rend() && checked < 128; ++rit) {
                int64_t cand = *rit;
                if (cand >= end_cur) continue;
                ++checked;
                if (!suffix_equals(cand, end_cur, kMaxIndexLen)) continue;
                int64_t matched = kMaxIndexLen;
                while (matched < max_len && (cand - matched) >= 0) {
                    if (history_[static_cast<size_t>(cand - matched)] !=
                        history_[static_cast<size_t>(end_cur - matched)]) {
                        break;
                    }
                    ++matched;
                }
                if (matched > best_len) {
                    best_len = matched;
                    best_pos = cand;
                    if (best_len == max_len) break;
                }
            }
            if (best_pos >= 0) {
                int64_t start = best_pos + 1;
                int64_t take = std::min<int64_t>(max_k, n - start);
                return std::vector<int64_t>(
                    history_.begin() + start,
                    history_.begin() + start + take);
            }
        }
    }

    // O(1) hash lookup from longest indexed suffix down to min_len.
    for (int64_t len = idx_cap; len >= min_len; --len) {
        auto it = table_.find(keys[len]);
        if (it == table_.end()) continue;
        const auto& vec = it->second;
        for (auto rit = vec.rbegin(); rit != vec.rend(); ++rit) {
            int64_t cand = *rit;
            if (cand >= end_cur) continue;
            if (!suffix_equals(cand, end_cur, len)) continue;
            int64_t start = cand + 1;
            int64_t take = std::min<int64_t>(max_k, n - start);
            return std::vector<int64_t>(
                history_.begin() + start,
                history_.begin() + start + take);
        }
    }

    return {};
}

int64_t MateCppSuffixTrie::size() const {
    return static_cast<int64_t>(history_.size());
}

namespace {

constexpr int kPolyGraphPlanElems = 8;
constexpr int kOstinatoPlanElems = 12;

__global__ void polygraph_update_plan_kernel(
    int32_t* __restrict__ plan_buf,
    int32_t active_batch,
    int32_t max_batch,
    int32_t active_tokens,
    int32_t max_tokens,
    int32_t active_tiles,
    int32_t max_tiles,
    int32_t start_pos,
    int32_t seq_len) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        plan_buf[0] = active_batch;
        plan_buf[1] = max_batch;
        plan_buf[2] = active_tokens;
        plan_buf[3] = max_tokens;
        plan_buf[4] = active_tiles;
        plan_buf[5] = max_tiles;
        plan_buf[6] = start_pos;
        plan_buf[7] = seq_len;
    }
}

template <typename T>
__global__ void polygraph_tile_guard_copy_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    const int32_t* __restrict__ plan_buf,
    int64_t tile_elems) {
    if (static_cast<int32_t>(blockIdx.x) >= plan_buf[4]) {
        return;
    }
    const int64_t tile_base = static_cast<int64_t>(blockIdx.x) * tile_elems;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < tile_elems; i += static_cast<int64_t>(blockDim.x)) {
        dst[tile_base + i] = src[tile_base + i];
    }
}

__device__ __forceinline__ uint32_t compute_damoe_switch_bucket(
    int32_t active_experts,
    int32_t total_experts) {
    if (total_experts <= 0 || active_experts <= 0) {
        return 0u;
    }
    const int64_t total = static_cast<int64_t>(total_experts);
    const int64_t clamped = (active_experts > total_experts)
        ? total
        : static_cast<int64_t>(active_experts);
    if (clamped * 4 <= total) {
        return 0u;
    }
    if (clamped * 2 <= total) {
        return 1u;
    }
    return 2u;
}

__global__ void damoe_select_switch_bucket_kernel(
    const int32_t* __restrict__ active_experts,
    int32_t total_experts,
    int32_t* __restrict__ out_bucket,
    int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
        + static_cast<int64_t>(threadIdx.x);
    if (idx >= n) {
        return;
    }
    out_bucket[idx] = static_cast<int32_t>(
        compute_damoe_switch_bucket(active_experts[idx], total_experts));
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
__global__ void damoe_set_conditional_switch_kernel(
    cudaGraphConditionalHandle handle,
    const int32_t* __restrict__ active_experts,
    int32_t total_experts,
    int32_t* __restrict__ out_bucket) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint32_t bucket = compute_damoe_switch_bucket(active_experts[0], total_experts);
        if (out_bucket != nullptr) {
            out_bucket[0] = static_cast<int32_t>(bucket);
        }
        cudaGraphSetConditional(handle, bucket);
    }
}
#endif

__global__ void ostinato_budget_horizon_kernel(
    int32_t* __restrict__ plan_buf,
    int32_t plan_len,
    const int32_t* __restrict__ router_topk_ids,
    const uint8_t* __restrict__ hot_expert_mask,
    int32_t num_positions,
    int32_t top_k,
    int32_t num_experts,
    int32_t max_horizon,
    int32_t cold_budget,
    int32_t min_horizon) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    int32_t eff_max = (max_horizon < num_positions) ? max_horizon : num_positions;
    if (eff_max < 0) {
        eff_max = 0;
    }
    int32_t eff_min = (min_horizon < 1) ? 1 : min_horizon;
    if (eff_min > eff_max) {
        eff_min = eff_max;
    }
    const int32_t eff_budget = (cold_budget < 0) ? 0 : cold_budget;

    uint64_t seen_bits[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        seen_bits[i] = 0ull;
    }
    int32_t overflow_ids[64];
    int32_t overflow_n = 0;

    int32_t cum_cold = 0;
    int32_t best_h = eff_min;
    int32_t cold_at_best = 0;

    for (int32_t pos = 0; pos < eff_max; ++pos) {
        const int32_t base = pos * top_k;
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t eid = router_topk_ids[base + k];
            if (eid < 0 || eid >= num_experts) {
                continue;
            }
            if (hot_expert_mask[eid] != 0u) {
                continue;
            }
            bool already_seen = false;
            if (eid < 1024) {
                const int32_t word = eid >> 6;
                const uint64_t bit = 1ull << (eid & 63);
                if ((seen_bits[word] & bit) != 0ull) {
                    already_seen = true;
                } else {
                    seen_bits[word] |= bit;
                }
            } else {
                for (int32_t j = 0; j < overflow_n; ++j) {
                    if (overflow_ids[j] == eid) {
                        already_seen = true;
                        break;
                    }
                }
                if (!already_seen && overflow_n < 64) {
                    overflow_ids[overflow_n++] = eid;
                }
            }
            if (!already_seen) {
                ++cum_cold;
            }
        }

        const int32_t h = pos + 1;
        if (h == eff_min) {
            best_h = h;
            cold_at_best = cum_cold;
        }
        if (h >= eff_min && cum_cold <= eff_budget) {
            best_h = h;
            cold_at_best = cum_cold;
        }
    }

    plan_buf[2] = best_h;
    plan_buf[4] = best_h;
    if (plan_len >= kOstinatoPlanElems) {
        plan_buf[8] = best_h;
        plan_buf[9] = cold_at_best;
        plan_buf[10] = eff_budget;
        plan_buf[11] = plan_buf[11] + 1;
    }
}

}  // namespace

void mate_cuda_polygraph_update_plan(
    torch::Tensor plan_buf,
    int64_t active_batch,
    int64_t max_batch,
    int64_t active_tokens,
    int64_t max_tokens,
    int64_t active_tiles,
    int64_t max_tiles,
    int64_t start_pos,
    int64_t seq_len) {
    TORCH_CHECK(plan_buf.is_cuda(), "plan_buf must be a CUDA tensor");
    TORCH_CHECK(plan_buf.scalar_type() == torch::kInt32, "plan_buf must have int32 dtype");
    TORCH_CHECK(plan_buf.is_contiguous(), "plan_buf must be contiguous");
    TORCH_CHECK(
        plan_buf.numel() >= kPolyGraphPlanElems,
        "plan_buf must have at least 8 int32 elements");

    const c10::cuda::CUDAGuard device_guard(plan_buf.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    polygraph_update_plan_kernel<<<1, 1, 0, stream>>>(
        plan_buf.data_ptr<int32_t>(),
        static_cast<int32_t>(active_batch),
        static_cast<int32_t>(max_batch),
        static_cast<int32_t>(active_tokens),
        static_cast<int32_t>(max_tokens),
        static_cast<int32_t>(active_tiles),
        static_cast<int32_t>(max_tiles),
        static_cast<int32_t>(start_pos),
        static_cast<int32_t>(seq_len));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_polygraph_tile_guard_copy(
    torch::Tensor src,
    torch::Tensor dst,
    torch::Tensor plan_buf) {
    TORCH_CHECK(src.is_cuda() && dst.is_cuda() && plan_buf.is_cuda(),
        "src, dst, and plan_buf must be CUDA tensors");
    TORCH_CHECK(src.is_contiguous() && dst.is_contiguous() && plan_buf.is_contiguous(),
        "src, dst, and plan_buf must be contiguous");
    TORCH_CHECK(src.sizes() == dst.sizes(), "src and dst must have identical shapes");
    TORCH_CHECK(src.scalar_type() == dst.scalar_type(), "src and dst must have identical dtypes");
    TORCH_CHECK(src.dim() >= 1, "src must have at least 1 dimension [max_tiles, ...]");
    TORCH_CHECK(plan_buf.scalar_type() == torch::kInt32, "plan_buf must have int32 dtype");
    TORCH_CHECK(
        plan_buf.numel() >= kPolyGraphPlanElems,
        "plan_buf must have at least 8 int32 elements");

    const int64_t max_tiles = src.size(0);
    if (max_tiles <= 0 || src.numel() == 0) {
        return;
    }
    const int64_t tile_elems = src.numel() / max_tiles;
    const c10::cuda::CUDAGuard device_guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(static_cast<unsigned int>(max_tiles));
    const dim3 block(static_cast<unsigned int>(kBlockThreads));
    const int32_t* plan_ptr = plan_buf.data_ptr<int32_t>();

    switch (src.scalar_type()) {
        case torch::kFloat32:
            polygraph_tile_guard_copy_kernel<float><<<grid, block, 0, stream>>>(
                src.data_ptr<float>(), dst.data_ptr<float>(), plan_ptr, tile_elems);
            break;
        case torch::kFloat16:
            polygraph_tile_guard_copy_kernel<at::Half><<<grid, block, 0, stream>>>(
                src.data_ptr<at::Half>(), dst.data_ptr<at::Half>(), plan_ptr, tile_elems);
            break;
        case torch::kBFloat16:
            polygraph_tile_guard_copy_kernel<at::BFloat16><<<grid, block, 0, stream>>>(
                src.data_ptr<at::BFloat16>(), dst.data_ptr<at::BFloat16>(), plan_ptr, tile_elems);
            break;
        case torch::kInt32:
            polygraph_tile_guard_copy_kernel<int32_t><<<grid, block, 0, stream>>>(
                src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), plan_ptr, tile_elems);
            break;
        case torch::kInt64:
            polygraph_tile_guard_copy_kernel<int64_t><<<grid, block, 0, stream>>>(
                src.data_ptr<int64_t>(), dst.data_ptr<int64_t>(), plan_ptr, tile_elems);
            break;
        case torch::kUInt8:
            polygraph_tile_guard_copy_kernel<uint8_t><<<grid, block, 0, stream>>>(
                src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), plan_ptr, tile_elems);
            break;
        default:
            TORCH_CHECK(false, "unsupported dtype for mate_cuda_polygraph_tile_guard_copy");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_damoe_select_switch_bucket(
    torch::Tensor active_experts,
    int64_t total_experts,
    torch::Tensor out_bucket) {
    TORCH_CHECK(active_experts.is_cuda() && out_bucket.is_cuda(),
        "active_experts and out_bucket must be CUDA tensors");
    TORCH_CHECK(active_experts.scalar_type() == torch::kInt32,
        "active_experts must have int32 dtype");
    TORCH_CHECK(out_bucket.scalar_type() == torch::kInt32,
        "out_bucket must have int32 dtype");
    TORCH_CHECK(active_experts.is_contiguous() && out_bucket.is_contiguous(),
        "active_experts and out_bucket must be contiguous");
    TORCH_CHECK(out_bucket.numel() >= active_experts.numel(),
        "out_bucket must have at least active_experts.numel() elements");

    const int64_t n = active_experts.numel();
    if (n <= 0) {
        return;
    }
    const c10::cuda::CUDAGuard device_guard(active_experts.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int threads = 128;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    damoe_select_switch_bucket_kernel<<<blocks, threads, 0, stream>>>(
        active_experts.data_ptr<int32_t>(),
        static_cast<int32_t>(total_experts),
        out_bucket.data_ptr<int32_t>(),
        n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_ostinato_budget_horizon(
    torch::Tensor plan_buf,
    torch::Tensor router_topk_ids,
    torch::Tensor hot_expert_mask,
    int64_t max_horizon,
    int64_t cold_budget,
    int64_t min_horizon) {
    TORCH_CHECK(plan_buf.is_cuda() && router_topk_ids.is_cuda() && hot_expert_mask.is_cuda(),
        "plan_buf, router_topk_ids, and hot_expert_mask must be CUDA tensors");
    TORCH_CHECK(plan_buf.scalar_type() == torch::kInt32, "plan_buf must have int32 dtype");
    TORCH_CHECK(plan_buf.is_contiguous(), "plan_buf must be contiguous");
    TORCH_CHECK(
        plan_buf.numel() >= kPolyGraphPlanElems,
        "plan_buf must have at least 8 int32 elements");
    TORCH_CHECK(router_topk_ids.dim() == 2, "router_topk_ids must be 2D [num_positions, top_k]");
    TORCH_CHECK(hot_expert_mask.dim() == 1, "hot_expert_mask must be 1D [num_experts]");

    auto topk_c = router_topk_ids.to(torch::kInt32).contiguous();
    auto mask_c = hot_expert_mask.to(torch::kUInt8).contiguous();

    const c10::cuda::CUDAGuard device_guard(plan_buf.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ostinato_budget_horizon_kernel<<<1, 1, 0, stream>>>(
        plan_buf.data_ptr<int32_t>(),
        static_cast<int32_t>(plan_buf.numel()),
        topk_c.data_ptr<int32_t>(),
        mask_c.data_ptr<uint8_t>(),
        static_cast<int32_t>(topk_c.size(0)),
        static_cast<int32_t>(topk_c.size(1)),
        static_cast<int32_t>(mask_c.size(0)),
        static_cast<int32_t>(max_horizon),
        static_cast<int32_t>(cold_budget),
        static_cast<int32_t>(min_horizon));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

constexpr int kInt4Threads = 128;
constexpr int kInt4KChunk = 4096;
constexpr int kInt4MaxChunkU32 = kInt4KChunk / 4;
constexpr int kInt4MaxChunkGroups = kInt4KChunk / 32;
constexpr int kMaxSelectorRank = 1024;
constexpr int kMaxSelectorCands = 64;
constexpr int kMaxDFlashHeadDim = 256;
constexpr int kDFlashKvTile = 8;

inline int tensor_dtype_code(const torch::Tensor& t, const char* name) {
    if (t.scalar_type() == torch::kFloat32) return 0;
    if (t.scalar_type() == torch::kFloat16) return 1;
    if (t.scalar_type() == torch::kBFloat16) return 2;
    TORCH_CHECK(false, name, " must have float32, float16, or bfloat16 dtype");
    return 0;
}

__device__ __forceinline__ float load_typed_f32(const void* ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 2) {
        return load_as_f32<at::BFloat16>(static_cast<const at::BFloat16*>(ptr), idx);
    }
    if (dtype_code == 1) {
        return load_as_f32<at::Half>(static_cast<const at::Half*>(ptr), idx);
    }
    return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void store_typed_f32(void* ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == 2) {
        store_and_round_f32<at::BFloat16>(static_cast<at::BFloat16*>(ptr), idx, val);
    } else if (dtype_code == 1) {
        store_and_round_f32<at::Half>(static_cast<at::Half*>(ptr), idx, val);
    } else {
        static_cast<float*>(ptr)[idx] = val;
    }
}

__device__ __forceinline__ int64_t load_id_i64(const void* ptr, int64_t idx, bool is_i32) {
    if (is_i32) {
        return static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
    }
    return static_cast<const int64_t*>(ptr)[idx];
}

__device__ __forceinline__ void store_id_out(void* ptr, int64_t idx, int64_t val, bool is_i32) {
    if (is_i32) {
        static_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(val);
    } else {
        static_cast<int64_t*>(ptr)[idx] = val;
    }
}

__device__ __forceinline__ int32_t dp4a_s32(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + static_cast<int32_t>(pa[0]) * static_cast<int32_t>(pb[0])
             + static_cast<int32_t>(pa[1]) * static_cast<int32_t>(pb[1])
             + static_cast<int32_t>(pa[2]) * static_cast<int32_t>(pb[2])
             + static_cast<int32_t>(pa[3]) * static_cast<int32_t>(pb[3]);
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_m16n8k32_s8(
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

__device__ __forceinline__ int32_t clamp_q8(float v) {
    int32_t q = static_cast<int32_t>(rintf(v));
    if (q < -127) return -127;
    if (q > 127) return 127;
    return q;
}

__device__ __forceinline__ uint32_t pack_s8x4_u32(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2)));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ float apply_optional_softcap(float z, float softcap, float inv_softcap) {
    if (isnan(z)) return -1e30f;
    if (softcap > 0.0f) {
        return softcap * tanhf(z * inv_softcap);
    }
    return z;
}

__device__ __forceinline__ void warp_select_top16_from_256(
    const float* __restrict__ s_logits_row,
    int32_t cta_row_base,
    int32_t eff_valid,
    int lane,
    float* __restrict__ out_vals_16,
    int32_t* __restrict__ out_idx_16) {
    float rv[8];
    int32_t ri[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int loc = u * 32 + lane;
        const int32_t glob_r = cta_row_base + loc;
        if (glob_r < eff_valid) {
            rv[u] = s_logits_row[loc];
            ri[u] = glob_r;
        } else {
            rv[u] = -FLT_MAX;
            ri[u] = INT32_MAX;
        }
    }

    float picked_v = -FLT_MAX;
    int32_t picked_i = -1;
    #pragma unroll
    for (int k_it = 0; k_it < 16; ++k_it) {
        float best_v = rv[0];
        int32_t best_i = ri[0];
        int best_u = 0;
        #pragma unroll
        for (int u = 1; u < 8; ++u) {
            if (rv[u] > best_v || (rv[u] == best_v && ri[u] < best_i)) {
                best_v = rv[u];
                best_i = ri[u];
                best_u = u;
            }
        }
        float win_v = best_v;
        int32_t win_i = best_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, win_v, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, win_i, off);
            if (ov > win_v || (ov == win_v && oi < win_i)) {
                win_v = ov;
                win_i = oi;
            }
        }
        if (win_i < INT32_MAX && ri[best_u] == win_i) {
            rv[best_u] = -FLT_MAX;
            ri[best_u] = INT32_MAX;
        }
        if (lane == k_it) {
            picked_v = win_v;
            picked_i = (win_i < INT32_MAX) ? win_i : -1;
        }
    }
    if (lane < 16) {
        out_vals_16[lane] = picked_v;
        out_idx_16[lane] = picked_i;
    }
}

__device__ __forceinline__ void warp_merge_top16_from_64(
    const float* __restrict__ s_pass_row,
    int32_t pass_row_base,
    int32_t eff_valid,
    bool has_prev,
    const float* prev_vals_16,
    const int32_t* prev_idx_16,
    int lane,
    bool write_final,
    float* out_vals_16,
    int32_t* out_idx_16) {
    float rv[3];
    int32_t ri[3];
    const int32_t r0 = pass_row_base + lane;
    const int32_t r1 = pass_row_base + 32 + lane;
    if (r0 < eff_valid) {
        rv[0] = s_pass_row[lane];
        ri[0] = r0;
    } else {
        rv[0] = -FLT_MAX;
        ri[0] = INT32_MAX;
    }
    if (r1 < eff_valid) {
        rv[1] = s_pass_row[32 + lane];
        ri[1] = r1;
    } else {
        rv[1] = -FLT_MAX;
        ri[1] = INT32_MAX;
    }
    if (has_prev && lane < 16) {
        rv[2] = prev_vals_16[lane];
        ri[2] = prev_idx_16[lane];
    } else {
        rv[2] = -FLT_MAX;
        ri[2] = INT32_MAX;
    }

    float picked_v = -FLT_MAX;
    int32_t picked_i = INT32_MAX;
    #pragma unroll
    for (int k_it = 0; k_it < 16; ++k_it) {
        float best_v = rv[0];
        int32_t best_i = ri[0];
        int best_u = 0;
        if (rv[1] > best_v || (rv[1] == best_v && ri[1] < best_i)) {
            best_v = rv[1];
            best_i = ri[1];
            best_u = 1;
        }
        if (rv[2] > best_v || (rv[2] == best_v && ri[2] < best_i)) {
            best_v = rv[2];
            best_i = ri[2];
            best_u = 2;
        }
        float win_v = best_v;
        int32_t win_i = best_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, win_v, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, win_i, off);
            if (ov > win_v || (ov == win_v && oi < win_i)) {
                win_v = ov;
                win_i = oi;
            }
        }
        if (win_i < INT32_MAX && ri[best_u] == win_i) {
            rv[best_u] = -FLT_MAX;
            ri[best_u] = INT32_MAX;
        }
        if (lane == k_it) {
            picked_v = win_v;
            picked_i = win_i;
        }
    }
    if (lane < 16) {
        out_vals_16[lane] = picked_v;
        out_idx_16[lane] = (write_final && picked_i >= INT32_MAX) ? -1 : picked_i;
    }
}

// Sub-kernel A1: per-group symmetric INT8 activation quantization + 8*sum(qx).
template <int G, typename XType>
__global__ void __launch_bounds__(256) quantize_act_int8_group_kernel(
    const XType* __restrict__ x,
    int64_t x_row_stride,
    int64_t M,
    int64_t K,
    int64_t K_pad,
    int64_t num_groups,
    uint32_t* __restrict__ x_q8_u32,
    float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum8) {
    constexpr int kLanesPerGroup = G / 4;
    const int64_t total_groups = M * num_groups;
    const int64_t global_tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t grp_linear = global_tid / kLanesPerGroup;
    const int sub = static_cast<int>(threadIdx.x) & (kLanesPerGroup - 1);
    const bool active = (grp_linear < total_groups);

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    int64_t m = 0;
    int64_t g = 0;

    if (active) {
        m = grp_linear / num_groups;
        g = grp_linear - m * num_groups;
        const int64_t k_base = g * G + static_cast<int64_t>(sub) * 4;
        const XType* row_ptr = x + m * x_row_stride;
        if (k_base + 3 < K && is_vec4_aligned<XType>(row_ptr + k_base)) {
            float fv[4];
            load_vec4_f32<XType>(row_ptr, k_base, fv);
            v0 = fv[0];
            v1 = fv[1];
            v2 = fv[2];
            v3 = fv[3];
        } else {
            if (k_base + 0 < K) v0 = load_as_f32<XType>(row_ptr, k_base + 0);
            if (k_base + 1 < K) v1 = load_as_f32<XType>(row_ptr, k_base + 1);
            if (k_base + 2 < K) v2 = load_as_f32<XType>(row_ptr, k_base + 2);
            if (k_base + 3 < K) v3 = load_as_f32<XType>(row_ptr, k_base + 3);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = kLanesPerGroup / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

    const int32_t q0 = clamp_q8(v0 * inv_sc);
    const int32_t q1 = clamp_q8(v1 * inv_sc);
    const int32_t q2 = clamp_q8(v2 * inv_sc);
    const int32_t q3 = clamp_q8(v3 * inv_sc);

    int32_t lsum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = kLanesPerGroup / 2; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
    }

    if (active) {
        const int64_t u32_per_row = K_pad >> 2;
        x_q8_u32[m * u32_per_row + g * kLanesPerGroup + sub] = pack_s8x4_u32(q0, q1, q2, q3);
        if (sub == 0) {
            x_scale[grp_linear] = sc;
            x_sum8[grp_linear] = lsum * 8;
        }
    }
}

// Sub-kernel A2: M == 1 bare-metal dp4a GEMV with 4 KB chunked SMEM staging and fused epilogue.
template <int G, int EPI_MODE>
__global__ void __launch_bounds__(kInt4Threads) int4_gemv_m1_dp4a_kernel(
    const uint32_t* __restrict__ x_q8_u32,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum8,
    const uint8_t* __restrict__ qweight,
    const void* __restrict__ qscale,
    int qscale_dtype_code,
    const void* __restrict__ bias,
    int bias_dtype_code,
    float softcap,
    float inv_softcap,
    int32_t N,
    int32_t K_pad,
    int32_t num_groups,
    int32_t eff_valid_vocab,
    int32_t num_ctas,
    void* __restrict__ out_y,
    int out_dtype_code,
    float* __restrict__ cta_vals,
    int32_t* __restrict__ cta_idx) {
    constexpr int SUBWARP = G / 16;
    constexpr int ROWS_PER_PASS = kInt4Threads / SUBWARP;
    constexpr int CTA_ROWS =
        (EPI_MODE == 2) ? 256 : ((EPI_MODE == 1) ? 64 : ROWS_PER_PASS);
    constexpr int NUM_PASSES = CTA_ROWS / ROWS_PER_PASS;

    __shared__ uint32_t s_xq8[kInt4MaxChunkU32];
    __shared__ float s_xscale[kInt4MaxChunkGroups];
    __shared__ int32_t s_xsum8[kInt4MaxChunkGroups];
    __shared__ float s_epi[(EPI_MODE == 2) ? 256 : 8];
    __shared__ int32_t s_epi_idx[(EPI_MODE == 1) ? 8 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int sub = tid & (SUBWARP - 1);
    const int sub_row = tid / SUBWARP;
    const int32_t cta_idx_x = static_cast<int32_t>(blockIdx.x);
    const int32_t cta_row_base = cta_idx_x * CTA_ROWS;
    const int64_t w_row_u2_stride = static_cast<int64_t>(K_pad) >> 4;
    const uint2* w_u2_base = reinterpret_cast<const uint2*>(qweight);

    float acc[NUM_PASSES];
    #pragma unroll
    for (int p = 0; p < NUM_PASSES; ++p) {
        acc[p] = 0.0f;
    }

    for (int32_t k_chunk = 0; k_chunk < K_pad; k_chunk += kInt4KChunk) {
        const int32_t chunk_elems =
            (k_chunk + kInt4KChunk <= K_pad) ? kInt4KChunk : (K_pad - k_chunk);
        const int32_t chunk_u32 = chunk_elems >> 2;
        const int32_t chunk_groups = chunk_elems / G;
        const int32_t g_chunk_base = k_chunk / G;
        const int32_t u32_chunk_base = k_chunk >> 2;

        for (int i = tid; i < chunk_u32; i += kInt4Threads) {
            s_xq8[i] = x_q8_u32[u32_chunk_base + i];
        }
        for (int i = tid; i < chunk_groups; i += kInt4Threads) {
            s_xscale[i] = x_scale[g_chunk_base + i];
            s_xsum8[i] = x_sum8[g_chunk_base + i];
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < NUM_PASSES; ++p) {
            const int32_t row = cta_row_base + p * ROWS_PER_PASS + sub_row;
            if (row < N) {
                const uint2* w_row = w_u2_base + static_cast<int64_t>(row) * w_row_u2_stride;
                const int64_t sc_row_base = static_cast<int64_t>(row) * num_groups + g_chunk_base;
                for (int g_loc = 0; g_loc < chunk_groups; ++g_loc) {
                    const int g = g_chunk_base + g_loc;
                    const uint2 w_u2 = w_row[g * SUBWARP + sub];
                    const int x_u32_off = ((g_loc * G) + ((sub >> 1) << 5) + ((sub & 1) << 3)) >> 2;
                    int32_t dot = 0;
                    dot = dp4a_s32(w_u2.x & 0x0F0F0F0Fu, s_xq8[x_u32_off + 0], dot);
                    dot = dp4a_s32(w_u2.y & 0x0F0F0F0Fu, s_xq8[x_u32_off + 1], dot);
                    dot = dp4a_s32((w_u2.x >> 4) & 0x0F0F0F0Fu, s_xq8[x_u32_off + 4], dot);
                    dot = dp4a_s32((w_u2.y >> 4) & 0x0F0F0F0Fu, s_xq8[x_u32_off + 5], dot);
                    const int32_t zp_term = (sub == 0) ? s_xsum8[g_loc] : 0;
                    const float w_sc = load_typed_f32(qscale, sc_row_base + g_loc, qscale_dtype_code);
                    acc[p] = fmaf(
                        static_cast<float>(dot - zp_term), w_sc * s_xscale[g_loc], acc[p]);
                }
            }
        }
        __syncthreads();
    }

    float best_v = -FLT_MAX;
    int32_t best_r = INT32_MAX;

    #pragma unroll
    for (int p = 0; p < NUM_PASSES; ++p) {
        float z = acc[p];
        #pragma unroll
        for (int off = SUBWARP / 2; off > 0; off >>= 1) {
            z += __shfl_down_sync(0xFFFFFFFFu, z, off);
        }
        if (sub == 0) {
            const int32_t row = cta_row_base + p * ROWS_PER_PASS + sub_row;
            if (row < N) {
                if (bias != nullptr) {
                    z += load_typed_f32(bias, row, bias_dtype_code);
                }
                z = apply_optional_softcap(z, softcap, inv_softcap);
                if constexpr (EPI_MODE == 0) {
                    store_typed_f32(out_y, row, z, out_dtype_code);
                } else if constexpr (EPI_MODE == 1) {
                    if (row < eff_valid_vocab) {
                        if (z > best_v || (z == best_v && row < best_r)) {
                            best_v = z;
                            best_r = row;
                        }
                    }
                } else if constexpr (EPI_MODE == 2) {
                    s_epi[p * ROWS_PER_PASS + sub_row] =
                        (row < eff_valid_vocab) ? z : -FLT_MAX;
                }
            } else if constexpr (EPI_MODE == 2) {
                s_epi[p * ROWS_PER_PASS + sub_row] = -FLT_MAX;
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;

    if constexpr (EPI_MODE == 1) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_r, off);
            if (ov > best_v || (ov == best_v && oi < best_r)) {
                best_v = ov;
                best_r = oi;
            }
        }
        if (lane == 0) {
            s_epi[wid] = best_v;
            s_epi_idx[wid] = best_r;
        }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 4) ? s_epi[lane] : -FLT_MAX;
            int32_t r = (lane < 4) ? s_epi_idx[lane] : INT32_MAX;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
                const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, r, off);
                if (ov > v || (ov == v && oi < r)) {
                    v = ov;
                    r = oi;
                }
            }
            if (lane == 0) {
                cta_vals[cta_idx_x] = v;
                cta_idx[cta_idx_x] = (r < INT32_MAX) ? r : 0;
            }
        }
    } else if constexpr (EPI_MODE == 2) {
        __syncthreads();
        if (wid == 0) {
            warp_select_top16_from_256(
                s_epi,
                cta_row_base,
                eff_valid_vocab,
                lane,
                cta_vals + static_cast<int64_t>(cta_idx_x) * 16,
                cta_idx + static_cast<int64_t>(cta_idx_x) * 16);
        }
    }
}

__device__ __forceinline__ void transpose_4x4_u32_quad(
    uint4 v,
    int tid_in_grp,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& w2,
    uint32_t& w3) {
    const bool odd0 = (tid_in_grp & 1) != 0;
    uint32_t s0 = odd0 ? v.x : v.y;
    uint32_t s1 = odd0 ? v.z : v.w;
    s0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    const uint32_t p0 = odd0 ? s0 : v.x;
    const uint32_t p1 = odd0 ? v.y : s0;
    const uint32_t p2 = odd0 ? s1 : v.z;
    const uint32_t p3 = odd0 ? v.w : s1;

    const bool odd1 = (tid_in_grp & 2) != 0;
    uint32_t q0 = odd1 ? p0 : p2;
    uint32_t q1 = odd1 ? p1 : p3;
    q0 = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
    q1 = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
    w0 = odd1 ? q0 : p0;
    w1 = odd1 ? q1 : p1;
    w2 = odd1 ? p2 : q0;
    w3 = odd1 ? p3 : q1;
}

// Sub-kernel A3: M >= 2 Swap-AB mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 + dp4a fallback.
// Reads x_q8_u32, x_scale, and x_sum8 directly via L1/L2 __ldg with zero inner barriers.
template <int G, int N_TILES, int EPI_MODE>
__global__ void __launch_bounds__(kInt4Threads, 4) int4_gemm_imma_kernel(
    const uint32_t* __restrict__ x_q8_u32,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum8,
    const uint8_t* __restrict__ qweight,
    const void* __restrict__ qscale,
    int qscale_dtype_code,
    const void* __restrict__ bias,
    int bias_dtype_code,
    float softcap,
    float inv_softcap,
    int32_t M,
    int32_t N,
    int32_t K_pad,
    int32_t num_groups,
    int32_t eff_valid_vocab,
    int32_t num_ctas,
    int32_t split_k,
    void* __restrict__ out_y,
    int out_dtype_code,
    float* __restrict__ cta_vals,
    int32_t* __restrict__ cta_idx) {
    constexpr int M_TILE = 8 * N_TILES;
    constexpr int G_U32 = G / 4;
    constexpr int BLOCKS32_PER_GROUP = G / 32;
    constexpr int NUM_PASSES = (EPI_MODE == 2) ? 4 : 1;
    constexpr int CTA_ROWS = 64 * NUM_PASSES;

    __shared__ float s_arg_v[(EPI_MODE == 1) ? 4 : 1][(EPI_MODE == 1) ? M_TILE : 1];
    __shared__ int32_t s_arg_i[(EPI_MODE == 1) ? 4 : 1][(EPI_MODE == 1) ? M_TILE : 1];
    // Per-pass 64-logit staging + running top-16 keeps EPI_MODE==2 SMEM at 6 KB (M=16) / 3 KB (M=8).
    __shared__ float s_pass_logits[(EPI_MODE == 2) ? M_TILE : 1][(EPI_MODE == 2) ? 64 : 1];
    __shared__ float s_top_v[(EPI_MODE == 2) ? M_TILE : 1][(EPI_MODE == 2) ? 16 : 1];
    __shared__ int32_t s_top_i[(EPI_MODE == 2) ? M_TILE : 1][(EPI_MODE == 2) ? 16 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int32_t cta_idx_x = static_cast<int32_t>(blockIdx.x);
    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * M_TILE;
    const int32_t split_id = (EPI_MODE == 0) ? static_cast<int32_t>(blockIdx.z) : 0;
    const int32_t cta_row_base = cta_idx_x * CTA_ROWS;
    const int64_t x_row_u32_stride = static_cast<int64_t>(K_pad) >> 2;
    const int64_t w_row_u32_stride = static_cast<int64_t>(K_pad) >> 3;
    const uint32_t* w_u32_base = reinterpret_cast<const uint32_t*>(qweight);

    int32_t g_start = 0;
    int32_t g_end = num_groups;
    if constexpr (EPI_MODE == 0) {
        if (split_k > 1) {
            const int32_t groups_per_split = (num_groups + split_k - 1) / split_k;
            g_start = split_id * groups_per_split;
            g_end = (g_start + groups_per_split < num_groups)
                ? (g_start + groups_per_split)
                : num_groups;
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t* x_imma_row[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int32_t m_imma = m_base + nt * 8 + group_id;
        x_imma_row[nt] = (m_imma < M)
            ? (x_q8_u32 + static_cast<int64_t>(m_imma) * x_row_u32_stride + tid_in_grp)
            : nullptr;
    }
#endif

    for (int pass = 0; pass < NUM_PASSES; ++pass) {
        const int32_t row_base = cta_row_base + pass * 64 + wid * 16;
        const int32_t r_lo = row_base + group_id;
        const int32_t r_hi = row_base + group_id + 8;

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        const uint32_t* w_lo_row = (r_lo < N)
            ? (w_u32_base + static_cast<int64_t>(r_lo) * w_row_u32_stride)
            : nullptr;
        const uint32_t* w_hi_row = (r_hi < N)
            ? (w_u32_base + static_cast<int64_t>(r_hi) * w_row_u32_stride)
            : nullptr;
        const uint4* w_lo_u4 = (w_lo_row != nullptr)
            ? (reinterpret_cast<const uint4*>(w_lo_row) + tid_in_grp)
            : nullptr;
        const uint4* w_hi_u4 = (w_hi_row != nullptr)
            ? (reinterpret_cast<const uint4*>(w_hi_row) + tid_in_grp)
            : nullptr;
        const int64_t qsc_lo_base = static_cast<int64_t>(r_lo) * num_groups;
        const int64_t qsc_hi_base = static_cast<int64_t>(r_hi) * num_groups;

        uint4 q_lo_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi_cur = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (BLOCKS32_PER_GROUP == 4) {
            if (g_start < g_end) {
                const int64_t g0_u4 = static_cast<int64_t>(g_start) * 4;
                q_lo_cur = (w_lo_u4 != nullptr) ? __ldg(w_lo_u4 + g0_u4) : make_uint4(0u, 0u, 0u, 0u);
                q_hi_cur = (w_hi_u4 != nullptr) ? __ldg(w_hi_u4 + g0_u4) : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        for (int32_t g = g_start; g < g_end; ++g) {
            int32_t tmp[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                tmp[nt][0] = 0;
                tmp[nt][1] = 0;
                tmp[nt][2] = 0;
                tmp[nt][3] = 0;
            }

            uint4 q_lo_next = make_uint4(0u, 0u, 0u, 0u);
            uint4 q_hi_next = make_uint4(0u, 0u, 0u, 0u);
            uint32_t w_lo_arr[BLOCKS32_PER_GROUP];
            uint32_t w_hi_arr[BLOCKS32_PER_GROUP];
            if constexpr (BLOCKS32_PER_GROUP == 4) {
                if (g + 1 < g_end) {
                    const int64_t gn_u4 = static_cast<int64_t>(g + 1) * 4;
                    q_lo_next = (w_lo_u4 != nullptr) ? __ldg(w_lo_u4 + gn_u4) : make_uint4(0u, 0u, 0u, 0u);
                    q_hi_next = (w_hi_u4 != nullptr) ? __ldg(w_hi_u4 + gn_u4) : make_uint4(0u, 0u, 0u, 0u);
                }
                transpose_4x4_u32_quad(
                    q_lo_cur, tid_in_grp, w_lo_arr[0], w_lo_arr[1], w_lo_arr[2], w_lo_arr[3]);
                transpose_4x4_u32_quad(
                    q_hi_cur, tid_in_grp, w_hi_arr[0], w_hi_arr[1], w_hi_arr[2], w_hi_arr[3]);
            } else {
                const int64_t g_w_off = static_cast<int64_t>(g) * BLOCKS32_PER_GROUP * 4 + tid_in_grp;
                #pragma unroll
                for (int blk = 0; blk < BLOCKS32_PER_GROUP; ++blk) {
                    w_lo_arr[blk] = (w_lo_row != nullptr) ? __ldg(w_lo_row + g_w_off + blk * 4) : 0u;
                    w_hi_arr[blk] = (w_hi_row != nullptr) ? __ldg(w_hi_row + g_w_off + blk * 4) : 0u;
                }
            }

            const int64_t g_u32_base = static_cast<int64_t>(g) * G_U32;
            #pragma unroll
            for (int blk = 0; blk < BLOCKS32_PER_GROUP; ++blk) {
                const uint32_t word_lo = w_lo_arr[blk];
                const uint32_t word_hi = w_hi_arr[blk];
                const uint32_t a0 = word_lo & 0x0F0F0F0Fu;
                const uint32_t a2 = (word_lo >> 4) & 0x0F0F0F0Fu;
                const uint32_t a1 = word_hi & 0x0F0F0F0Fu;
                const uint32_t a3 = (word_hi >> 4) & 0x0F0F0F0Fu;
                const int64_t blk_u32_off = g_u32_base + blk * 8;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const uint32_t* x_ptr = x_imma_row[nt];
                    const uint32_t b0 = (x_ptr != nullptr) ? __ldg(x_ptr + blk_u32_off) : 0u;
                    const uint32_t b1 = (x_ptr != nullptr) ? __ldg(x_ptr + blk_u32_off + 4) : 0u;
                    mma_m16n8k32_s8(
                        tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3],
                        a0, a1, a2, a3,
                        b0, b1,
                        tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3]);
                }
#else
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int src_lane = (group_id << 2) | t;
                    const uint32_t w_lo_k0 = __shfl_sync(0xFFFFFFFFu, a0, src_lane);
                    const uint32_t w_lo_k16 = __shfl_sync(0xFFFFFFFFu, a2, src_lane);
                    const uint32_t w_hi_k0 = __shfl_sync(0xFFFFFFFFu, a1, src_lane);
                    const uint32_t w_hi_k16 = __shfl_sync(0xFFFFFFFFu, a3, src_lane);
                    const int64_t u_off = blk_u32_off + t;
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int32_t m0_glob = m_base + nt * 8 + 2 * tid_in_grp;
                        const int32_t m1_glob = m0_glob + 1;
                        const uint32_t x0_k0 = (m0_glob < M)
                            ? __ldg(x_q8_u32 + static_cast<int64_t>(m0_glob) * x_row_u32_stride + u_off)
                            : 0u;
                        const uint32_t x0_k16 = (m0_glob < M)
                            ? __ldg(x_q8_u32 + static_cast<int64_t>(m0_glob) * x_row_u32_stride + u_off + 4)
                            : 0u;
                        const uint32_t x1_k0 = (m1_glob < M)
                            ? __ldg(x_q8_u32 + static_cast<int64_t>(m1_glob) * x_row_u32_stride + u_off)
                            : 0u;
                        const uint32_t x1_k16 = (m1_glob < M)
                            ? __ldg(x_q8_u32 + static_cast<int64_t>(m1_glob) * x_row_u32_stride + u_off + 4)
                            : 0u;
                        tmp[nt][0] = dp4a_s32(w_lo_k0, x0_k0, dp4a_s32(w_lo_k16, x0_k16, tmp[nt][0]));
                        tmp[nt][1] = dp4a_s32(w_lo_k0, x1_k0, dp4a_s32(w_lo_k16, x1_k16, tmp[nt][1]));
                        tmp[nt][2] = dp4a_s32(w_hi_k0, x0_k0, dp4a_s32(w_hi_k16, x0_k16, tmp[nt][2]));
                        tmp[nt][3] = dp4a_s32(w_hi_k0, x1_k0, dp4a_s32(w_hi_k16, x1_k16, tmp[nt][3]));
                    }
                }
#endif
            }

            const float w_sc_lo = (r_lo < N)
                ? load_typed_f32(qscale, qsc_lo_base + g, qscale_dtype_code)
                : 0.0f;
            const float w_sc_hi = (r_hi < N)
                ? load_typed_f32(qscale, qsc_hi_base + g, qscale_dtype_code)
                : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int32_t m0_glob = m_base + nt * 8 + 2 * tid_in_grp;
                const int32_t m1_glob = m0_glob + 1;
                const int64_t g0_idx = static_cast<int64_t>(m0_glob) * num_groups + g;
                const int64_t g1_idx = static_cast<int64_t>(m1_glob) * num_groups + g;
                const float xs0 = (m0_glob < M) ? __ldg(x_scale + g0_idx) : 0.0f;
                const float xs1 = (m1_glob < M) ? __ldg(x_scale + g1_idx) : 0.0f;
                const int32_t s8_0 = (m0_glob < M) ? __ldg(x_sum8 + g0_idx) : 0;
                const int32_t s8_1 = (m1_glob < M) ? __ldg(x_sum8 + g1_idx) : 0;
                acc[nt][0] = fmaf(static_cast<float>(tmp[nt][0] - s8_0), w_sc_lo * xs0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(tmp[nt][1] - s8_1), w_sc_lo * xs1, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(tmp[nt][2] - s8_0), w_sc_hi * xs0, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(tmp[nt][3] - s8_1), w_sc_hi * xs1, acc[nt][3]);
            }

            if constexpr (BLOCKS32_PER_GROUP == 4) {
                q_lo_cur = q_lo_next;
                q_hi_cur = q_hi_next;
            }
        }

        if constexpr (EPI_MODE == 0) {
            if (split_k > 1) {
                const int64_t split_base = static_cast<int64_t>(split_id) * M * N;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int32_t m0 = m_base + nt * 8 + 2 * tid_in_grp;
                    const int32_t m1 = m0 + 1;
                    if (r_lo < N) {
                        if (m0 < M) cta_vals[split_base + static_cast<int64_t>(m0) * N + r_lo] = acc[nt][0];
                        if (m1 < M) cta_vals[split_base + static_cast<int64_t>(m1) * N + r_lo] = acc[nt][1];
                    }
                    if (r_hi < N) {
                        if (m0 < M) cta_vals[split_base + static_cast<int64_t>(m0) * N + r_hi] = acc[nt][2];
                        if (m1 < M) cta_vals[split_base + static_cast<int64_t>(m1) * N + r_hi] = acc[nt][3];
                    }
                }
            } else {
                const float b_lo = (bias != nullptr && r_lo < N)
                    ? load_typed_f32(bias, r_lo, bias_dtype_code)
                    : 0.0f;
                const float b_hi = (bias != nullptr && r_hi < N)
                    ? load_typed_f32(bias, r_hi, bias_dtype_code)
                    : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const float y0 = apply_optional_softcap(acc[nt][0] + b_lo, softcap, inv_softcap);
                    const float y1 = apply_optional_softcap(acc[nt][1] + b_lo, softcap, inv_softcap);
                    const float y2 = apply_optional_softcap(acc[nt][2] + b_hi, softcap, inv_softcap);
                    const float y3 = apply_optional_softcap(acc[nt][3] + b_hi, softcap, inv_softcap);
                    const int32_t m0 = m_base + nt * 8 + 2 * tid_in_grp;
                    const int32_t m1 = m0 + 1;
                    if (r_lo < N) {
                        if (m0 < M) store_typed_f32(out_y, static_cast<int64_t>(m0) * N + r_lo, y0, out_dtype_code);
                        if (m1 < M) store_typed_f32(out_y, static_cast<int64_t>(m1) * N + r_lo, y1, out_dtype_code);
                    }
                    if (r_hi < N) {
                        if (m0 < M) store_typed_f32(out_y, static_cast<int64_t>(m0) * N + r_hi, y2, out_dtype_code);
                        if (m1 < M) store_typed_f32(out_y, static_cast<int64_t>(m1) * N + r_hi, y3, out_dtype_code);
                    }
                }
            }
        } else {
            const float b_lo = (bias != nullptr && r_lo < N)
                ? load_typed_f32(bias, r_lo, bias_dtype_code)
                : 0.0f;
            const float b_hi = (bias != nullptr && r_hi < N)
                ? load_typed_f32(bias, r_hi, bias_dtype_code)
                : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                acc[nt][0] = apply_optional_softcap(acc[nt][0] + b_lo, softcap, inv_softcap);
                acc[nt][1] = apply_optional_softcap(acc[nt][1] + b_lo, softcap, inv_softcap);
                acc[nt][2] = apply_optional_softcap(acc[nt][2] + b_hi, softcap, inv_softcap);
                acc[nt][3] = apply_optional_softcap(acc[nt][3] + b_hi, softcap, inv_softcap);
            }

            if constexpr (EPI_MODE == 1) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    #pragma unroll
                    for (int pair_bit = 0; pair_bit < 2; ++pair_bit) {
                        const int m_loc = nt * 8 + 2 * tid_in_grp + pair_bit;
                        float bv = -FLT_MAX;
                        int32_t bi = INT32_MAX;
                        const float v_lo = (pair_bit == 0) ? acc[nt][0] : acc[nt][1];
                        const float v_hi = (pair_bit == 0) ? acc[nt][2] : acc[nt][3];
                        if (r_lo < eff_valid_vocab) {
                            bv = v_lo;
                            bi = r_lo;
                        }
                        if (r_hi < eff_valid_vocab) {
                            if (v_hi > bv || (v_hi == bv && r_hi < bi)) {
                                bv = v_hi;
                                bi = r_hi;
                            }
                        }
                        #pragma unroll
                        for (int off = 16; off >= 4; off >>= 1) {
                            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                            if (ov > bv || (ov == bv && oi < bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (group_id == 0) {
                            s_arg_v[wid][m_loc] = bv;
                            s_arg_i[wid][m_loc] = bi;
                        }
                    }
                }
                __syncthreads();
                if (tid < M_TILE && (m_base + tid) < M) {
                    float fv = -FLT_MAX;
                    int32_t fi = INT32_MAX;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float cv = s_arg_v[w][tid];
                        const int32_t ci = s_arg_i[w][tid];
                        if (cv > fv || (cv == fv && ci < fi)) {
                            fv = cv;
                            fi = ci;
                        }
                    }
                    const int64_t out_off =
                        static_cast<int64_t>(m_base + tid) * num_ctas + cta_idx_x;
                    cta_vals[out_off] = fv;
                    cta_idx[out_off] = (fi < INT32_MAX) ? fi : 0;
                }
            } else if constexpr (EPI_MODE == 2) {
                const int loc_lo = wid * 16 + group_id;
                const int loc_hi = loc_lo + 8;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int m0 = nt * 8 + 2 * tid_in_grp;
                    const int m1 = m0 + 1;
                    s_pass_logits[m0][loc_lo] = (r_lo < eff_valid_vocab) ? acc[nt][0] : -FLT_MAX;
                    s_pass_logits[m1][loc_lo] = (r_lo < eff_valid_vocab) ? acc[nt][1] : -FLT_MAX;
                    s_pass_logits[m0][loc_hi] = (r_hi < eff_valid_vocab) ? acc[nt][2] : -FLT_MAX;
                    s_pass_logits[m1][loc_hi] = (r_hi < eff_valid_vocab) ? acc[nt][3] : -FLT_MAX;
                }
                __syncthreads();
                const int32_t pass_row_base = cta_row_base + pass * 64;
                const bool is_last_pass = (pass == NUM_PASSES - 1);
                for (int m_loc = wid; m_loc < M_TILE; m_loc += 4) {
                    const int32_t m_glob = m_base + m_loc;
                    if (m_glob < M) {
                        const int64_t out_base =
                            (static_cast<int64_t>(m_glob) * num_ctas + cta_idx_x) * 16;
                        warp_merge_top16_from_64(
                            s_pass_logits[m_loc],
                            pass_row_base,
                            eff_valid_vocab,
                            pass > 0,
                            s_top_v[m_loc],
                            s_top_i[m_loc],
                            lane,
                            is_last_pass,
                            is_last_pass ? (cta_vals + out_base) : s_top_v[m_loc],
                            is_last_pass ? (cta_idx + out_base) : s_top_i[m_loc]);
                    }
                }
                if (!is_last_pass) {
                    __syncthreads();
                }
            }
        }
    }
}

// Split-K reduction epilogue for small-N INT4 linear projections.
__global__ void __launch_bounds__(256) int4_linear_splitk_reduce_kernel(
    const float* __restrict__ partial_vals,
    const void* __restrict__ bias,
    int bias_dtype_code,
    float softcap,
    float inv_softcap,
    int32_t split_k,
    int32_t M,
    int32_t N,
    void* __restrict__ out_y,
    int out_dtype_code) {
    const int64_t total = static_cast<int64_t>(M) * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    float sum = 0.0f;
    if (split_k == 8) {
        sum = (__ldg(partial_vals + idx) + __ldg(partial_vals + idx + total))
            + (__ldg(partial_vals + idx + 2 * total) + __ldg(partial_vals + idx + 3 * total))
            + (__ldg(partial_vals + idx + 4 * total) + __ldg(partial_vals + idx + 5 * total))
            + (__ldg(partial_vals + idx + 6 * total) + __ldg(partial_vals + idx + 7 * total));
    } else if (split_k == 4) {
        sum = __ldg(partial_vals + idx)
            + __ldg(partial_vals + idx + total)
            + __ldg(partial_vals + idx + 2 * total)
            + __ldg(partial_vals + idx + 3 * total);
    } else if (split_k == 2) {
        sum = __ldg(partial_vals + idx) + __ldg(partial_vals + idx + total);
    } else {
        for (int32_t s = 0; s < split_k; ++s) {
            sum += __ldg(partial_vals + idx + static_cast<int64_t>(s) * total);
        }
    }

    if (bias != nullptr) {
        const int32_t col = static_cast<int32_t>(idx % N);
        sum += load_typed_f32(bias, col, bias_dtype_code);
    }
    sum = apply_optional_softcap(sum, softcap, inv_softcap);
    store_typed_f32(out_y, idx, sum, out_dtype_code);
}

// Stage-2 argmax reducer across CTAs with optional EAGLE-3 d2t offset.
__global__ void __launch_bounds__(256) int4_argmax_stage2_kernel(
    const float* __restrict__ cta_vals,
    const int32_t* __restrict__ cta_idx,
    const int64_t* __restrict__ d2t,
    int32_t M,
    int32_t num_ctas,
    float* __restrict__ out_vals,
    void* __restrict__ out_tokens,
    bool out_is_i32) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const float* v_row = cta_vals + static_cast<int64_t>(m) * num_ctas;
    const int32_t* i_row = cta_idx + static_cast<int64_t>(m) * num_ctas;

    float best_v = -FLT_MAX;
    int64_t best_i = INT64_MAX;
    for (int c = static_cast<int>(threadIdx.x); c < num_ctas; c += 256) {
        const float v = v_row[c];
        const int64_t idx = static_cast<int64_t>(i_row[c]);
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    warp_argmax(best_v, best_i);

    __shared__ float s_v[8];
    __shared__ int64_t s_i[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) {
        s_v[wid] = best_v;
        s_i[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float fv = (lane < 8) ? s_v[lane] : -FLT_MAX;
        int64_t fi = (lane < 8) ? s_i[lane] : INT64_MAX;
        warp_argmax(fv, fi);
        if (lane == 0) {
            int64_t chosen = (fi < INT64_MAX && fi >= 0) ? fi : 0;
            if (d2t != nullptr) {
                chosen += d2t[chosen];
            }
            store_id_out(out_tokens, m, chosen, out_is_i32);
            if (out_vals != nullptr) {
                out_vals[m] = fv;
            }
        }
    }
}

// Stage-2 top-k (k <= 16) reducer across CTAs (1 streaming pass + O(1) cursor merge).
__global__ void __launch_bounds__(256) int4_topk16_stage2_kernel(
    const float* __restrict__ cta_top_vals,
    const int32_t* __restrict__ cta_top_idx,
    const int64_t* __restrict__ d2t,
    int32_t M,
    int32_t total_cands,
    int32_t top_k,
    float* __restrict__ out_vals,
    void* __restrict__ out_idx,
    bool out_is_i32) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const float* v_row = cta_top_vals + static_cast<int64_t>(m) * total_cands;
    const int32_t* i_row = cta_top_idx + static_cast<int64_t>(m) * total_cands;

    float my_v[16];
    int32_t my_i[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        my_v[k] = -FLT_MAX;
        my_i[k] = INT32_MAX;
    }

    for (int c = static_cast<int>(threadIdx.x); c < total_cands; c += 256) {
        const int32_t idx = i_row[c];
        if (idx < 0) continue;
        const float val = v_row[c];
        if (val > my_v[15] || (val == my_v[15] && idx < my_i[15])) {
            my_v[15] = val;
            my_i[15] = idx;
            #pragma unroll
            for (int pos = 14; pos >= 0; --pos) {
                if (my_v[pos + 1] > my_v[pos] ||
                    (my_v[pos + 1] == my_v[pos] && my_i[pos + 1] < my_i[pos])) {
                    const float tv = my_v[pos];
                    const int32_t ti = my_i[pos];
                    my_v[pos] = my_v[pos + 1];
                    my_i[pos] = my_i[pos + 1];
                    my_v[pos + 1] = tv;
                    my_i[pos + 1] = ti;
                }
            }
        }
    }

    __shared__ float s_v[8];
    __shared__ int64_t s_i[8];
    __shared__ int s_tid[8];
    __shared__ int s_win_tid;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    int cur = 0;

    for (int k_it = 0; k_it < top_k; ++k_it) {
        float cv = (cur < 16) ? my_v[cur] : -FLT_MAX;
        int64_t ci = (cur < 16) ? static_cast<int64_t>(my_i[cur]) : INT64_MAX;
        int ctid = tid;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, cv, off);
            const int64_t oi = __shfl_down_sync(0xFFFFFFFFu, ci, off);
            const int ot = __shfl_down_sync(0xFFFFFFFFu, ctid, off);
            if (ov > cv || (ov == cv && oi < ci)) {
                cv = ov;
                ci = oi;
                ctid = ot;
            }
        }
        if (lane == 0) {
            s_v[wid] = cv;
            s_i[wid] = ci;
            s_tid[wid] = ctid;
        }
        __syncthreads();

        if (wid == 0) {
            float wv = (lane < 8) ? s_v[lane] : -FLT_MAX;
            int64_t wi = (lane < 8) ? s_i[lane] : INT64_MAX;
            int wtid = (lane < 8) ? s_tid[lane] : 256;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int64_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                const int ot = __shfl_down_sync(0xFFFFFFFFu, wtid, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                    wtid = ot;
                }
            }
            if (lane == 0) {
                const int64_t out_pos = static_cast<int64_t>(m) * top_k + k_it;
                out_vals[out_pos] = wv;
                int64_t chosen = (wi < INT64_MAX && wi >= 0) ? wi : 0;
                if (d2t != nullptr) {
                    chosen += d2t[chosen];
                }
                store_id_out(out_idx, out_pos, chosen, out_is_i32);
                s_win_tid = wtid;
            }
        }
        __syncthreads();
        if (tid == s_win_tid) {
            ++cur;
        }
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000U) ? (~u) : (u ^ 0x80000000U);
}

// Stage-2 exact top-k (16 < top_k <= 256) radix-select reducer across CTAs (CUDA-Graph safe).
// Outputs the exact top_k highest-scoring (val, idx) candidates (unordered) for stage-2 rescoring.
__global__ void __launch_bounds__(256) int4_topk_radix_stage2_kernel(
    const float* __restrict__ cta_top_vals,
    const int32_t* __restrict__ cta_top_idx,
    const int64_t* __restrict__ d2t,
    int32_t M,
    int32_t total_cands,
    int32_t top_k,
    float* __restrict__ out_vals,
    void* __restrict__ out_idx,
    bool out_is_i32) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const float* v_row = cta_top_vals + static_cast<int64_t>(m) * total_cands;
    const int32_t* i_row = cta_top_idx + static_cast<int64_t>(m) * total_cands;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_sum[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ int32_t s_all_valid;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_eq_cnt;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;

    if (tid == 0) {
        s_prefix = 0U;
        s_rem = static_cast<uint32_t>(top_k);
        s_all_valid = 0;
        s_gt_cnt = 0U;
        s_eq_cnt = 0U;
    }
    __syncthreads();

    uint32_t mask = 0U;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_rem = s_rem;

        s_hist[tid] = 0U;
        __syncthreads();

        for (int c = tid; c < total_cands; c += 256) {
            const int32_t idx = i_row[c];
            if (idx < 0) continue;
            const uint32_t key = float_to_ordered_u32(v_row[c]);
            if ((key & mask) == cur_prefix) {
                const uint32_t bucket = (key >> shift) & 0xFFU;
                atomicAdd(&s_hist[bucket], 1U);
            }
        }
        __syncthreads();

        // Descending inclusive scan: tid=0 corresponds to bin 255 (largest values).
        const uint32_t cnt = s_hist[255 - tid];
        uint32_t scan = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) {
                scan += up;
            }
        }
        if (lane == 31) {
            s_warp_sum[wid] = scan;
        }
        __syncthreads();

        if (wid == 0) {
            uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0U;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                if (lane >= off) {
                    ws += up;
                }
            }
            if (lane < 8) {
                s_warp_sum[lane] = ws;
            }
        }
        __syncthreads();

        const uint32_t warp_off = (wid > 0) ? s_warp_sum[wid - 1] : 0U;
        const uint32_t incl = scan + warp_off;
        const uint32_t excl = incl - cnt;

        if (tid == 255 && incl < cur_rem) {
            s_all_valid = 1;
        }
        if (excl < cur_rem && incl >= cur_rem) {
            const uint32_t bin = static_cast<uint32_t>(255 - tid);
            s_prefix = cur_prefix | (bin << shift);
            s_rem = cur_rem - excl;
        }
        __syncthreads();

        if (s_all_valid != 0) {
            break;
        }
        mask |= (0xFFU << shift);
    }

    const bool all_valid = (s_all_valid != 0);
    const uint32_t thresh_key = s_prefix;

    for (int c = tid; c < total_cands; c += 256) {
        const int32_t idx = i_row[c];
        if (idx < 0) continue;
        const float val = v_row[c];
        if (all_valid || float_to_ordered_u32(val) > thresh_key) {
            const uint32_t pos = atomicAdd(&s_gt_cnt, 1U);
            if (static_cast<int32_t>(pos) < top_k) {
                const int64_t out_pos = static_cast<int64_t>(m) * top_k + static_cast<int32_t>(pos);
                out_vals[out_pos] = val;
                int64_t chosen = static_cast<int64_t>(idx);
                if (d2t != nullptr) {
                    chosen += d2t[chosen];
                }
                store_id_out(out_idx, out_pos, chosen, out_is_i32);
            }
        }
    }
    __syncthreads();

    const uint32_t base_eq = s_gt_cnt;
    if (!all_valid && static_cast<int32_t>(base_eq) < top_k) {
        const uint32_t need_eq = static_cast<uint32_t>(top_k) - base_eq;
        for (int c = tid; c < total_cands; c += 256) {
            const int32_t idx = i_row[c];
            if (idx < 0) continue;
            const float val = v_row[c];
            if (float_to_ordered_u32(val) == thresh_key) {
                const uint32_t slot = atomicAdd(&s_eq_cnt, 1U);
                if (slot < need_eq) {
                    const int64_t out_pos =
                        static_cast<int64_t>(m) * top_k + static_cast<int32_t>(base_eq + slot);
                    out_vals[out_pos] = val;
                    int64_t chosen = static_cast<int64_t>(idx);
                    if (d2t != nullptr) {
                        chosen += d2t[chosen];
                    }
                    store_id_out(out_idx, out_pos, chosen, out_is_i32);
                }
            }
        }
        __syncthreads();
    }

    if (all_valid) {
        const int32_t filled = static_cast<int32_t>(base_eq);
        for (int32_t k_it = filled + tid; k_it < top_k; k_it += 256) {
            const int64_t out_pos = static_cast<int64_t>(m) * top_k + k_it;
            out_vals[out_pos] = -FLT_MAX;
            store_id_out(out_idx, out_pos, -1, out_is_i32);
        }
    }
}

template <int G, int N_TILES, int EPI_MODE>
static inline void int4_imma_prefer_l1_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                int4_gemm_imma_kernel<G, N_TILES, EPI_MODE>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            cudaGetLastError();
            configured = true;
        }
    }
}

template <int G>
void launch_int4_gemm_for_group(
    const torch::Tensor& x,
    const torch::Tensor& qweight,
    const torch::Tensor& qscale,
    int qscale_code,
    const void* bias_ptr,
    int bias_code,
    float softcap_f,
    float inv_softcap_f,
    int64_t epilogue_mode,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t K_pad,
    int32_t num_groups,
    int32_t eff_valid_vocab,
    int32_t top_k,
    int32_t split_k,
    uint32_t* x_q8_ptr,
    float* x_sc_ptr,
    int32_t* x_sum8_ptr,
    float* cta_vals_ptr,
    int32_t* cta_idx_ptr,
    void* out_y_ptr,
    int out_code,
    float* out_vals_ptr,
    void* out_idx_ptr,
    bool out_idx_is_i32,
    const int64_t* d2t_ptr,
    cudaStream_t stream) {
    {
        constexpr int kLanesPerGroup = G / 4;
        const int64_t total_lanes = static_cast<int64_t>(M) * num_groups * kLanesPerGroup;
        const unsigned int blocks = static_cast<unsigned int>((total_lanes + 255) / 256);
        const int64_t x_s0 = x.stride(0);
        if (x.scalar_type() == torch::kBFloat16) {
            quantize_act_int8_group_kernel<G, at::BFloat16><<<blocks, 256, 0, stream>>>(
                x.data_ptr<at::BFloat16>(), x_s0, M, K, K_pad, num_groups, x_q8_ptr, x_sc_ptr, x_sum8_ptr);
        } else if (x.scalar_type() == torch::kFloat16) {
            quantize_act_int8_group_kernel<G, at::Half><<<blocks, 256, 0, stream>>>(
                x.data_ptr<at::Half>(), x_s0, M, K, K_pad, num_groups, x_q8_ptr, x_sc_ptr, x_sum8_ptr);
        } else if (x.scalar_type() == torch::kFloat32) {
            quantize_act_int8_group_kernel<G, float><<<blocks, 256, 0, stream>>>(
                x.data_ptr<float>(), x_s0, M, K, K_pad, num_groups, x_q8_ptr, x_sc_ptr, x_sum8_ptr);
        } else {
            TORCH_CHECK(false, "unsupported x dtype for mate_cuda_int4_gemm");
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int32_t num_ctas = 0;
    if (M == 1) {
        if (epilogue_mode == kInt4EpiLinear) {
            constexpr int kRowsPerPass = kInt4Threads / (G / 16);
            num_ctas = (N + kRowsPerPass - 1) / kRowsPerPass;
            int4_gemv_m1_dp4a_kernel<G, 0><<<static_cast<unsigned int>(num_ctas), kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, N, K_pad, num_groups, eff_valid_vocab, num_ctas,
                out_y_ptr, out_code, nullptr, nullptr);
        } else if (epilogue_mode == kInt4EpiArgmax) {
            num_ctas = (N + 63) / 64;
            int4_gemv_m1_dp4a_kernel<G, 1><<<static_cast<unsigned int>(num_ctas), kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, N, K_pad, num_groups, eff_valid_vocab, num_ctas,
                nullptr, 0, cta_vals_ptr, cta_idx_ptr);
        } else {
            num_ctas = (N + 255) / 256;
            int4_gemv_m1_dp4a_kernel<G, 2><<<static_cast<unsigned int>(num_ctas), kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, N, K_pad, num_groups, eff_valid_vocab, num_ctas,
                nullptr, 0, cta_vals_ptr, cta_idx_ptr);
        }
    } else if (M <= 8) {
        if (epilogue_mode == kInt4EpiLinear) {
            num_ctas = (N + 63) / 64;
            dim3 grid(static_cast<unsigned int>(num_ctas), 1u, static_cast<unsigned int>(split_k));
            int4_imma_prefer_l1_carveout_once<G, 1, 0>(stream);
            int4_gemm_imma_kernel<G, 1, 0><<<grid, kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, M, N, K_pad, num_groups, eff_valid_vocab, num_ctas, split_k,
                out_y_ptr, out_code, cta_vals_ptr, nullptr);
        } else if (epilogue_mode == kInt4EpiArgmax) {
            num_ctas = (N + 63) / 64;
            dim3 grid(static_cast<unsigned int>(num_ctas), 1u);
            int4_imma_prefer_l1_carveout_once<G, 1, 1>(stream);
            int4_gemm_imma_kernel<G, 1, 1><<<grid, kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, M, N, K_pad, num_groups, eff_valid_vocab, num_ctas, 1,
                nullptr, 0, cta_vals_ptr, cta_idx_ptr);
        } else {
            num_ctas = (N + 255) / 256;
            dim3 grid(static_cast<unsigned int>(num_ctas), 1u);
            int4_imma_prefer_l1_carveout_once<G, 1, 2>(stream);
            int4_gemm_imma_kernel<G, 1, 2><<<grid, kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, M, N, K_pad, num_groups, eff_valid_vocab, num_ctas, 1,
                nullptr, 0, cta_vals_ptr, cta_idx_ptr);
        }
    } else {
        const unsigned int m_blocks = static_cast<unsigned int>((M + 15) / 16);
        if (epilogue_mode == kInt4EpiLinear) {
            num_ctas = (N + 63) / 64;
            dim3 grid(static_cast<unsigned int>(num_ctas), m_blocks, static_cast<unsigned int>(split_k));
            int4_imma_prefer_l1_carveout_once<G, 2, 0>(stream);
            int4_gemm_imma_kernel<G, 2, 0><<<grid, kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, M, N, K_pad, num_groups, eff_valid_vocab, num_ctas, split_k,
                out_y_ptr, out_code, cta_vals_ptr, nullptr);
        } else if (epilogue_mode == kInt4EpiArgmax) {
            num_ctas = (N + 63) / 64;
            dim3 grid(static_cast<unsigned int>(num_ctas), 1u);
            int4_imma_prefer_l1_carveout_once<G, 2, 1>(stream);
            int4_gemm_imma_kernel<G, 2, 1><<<grid, kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, M, N, K_pad, num_groups, eff_valid_vocab, num_ctas, 1,
                nullptr, 0, cta_vals_ptr, cta_idx_ptr);
        } else {
            num_ctas = (N + 255) / 256;
            dim3 grid(static_cast<unsigned int>(num_ctas), 1u);
            int4_imma_prefer_l1_carveout_once<G, 2, 2>(stream);
            int4_gemm_imma_kernel<G, 2, 2><<<grid, kInt4Threads, 0, stream>>>(
                x_q8_ptr, x_sc_ptr, x_sum8_ptr, qweight.data_ptr<uint8_t>(),
                qscale.data_ptr(), qscale_code, bias_ptr, bias_code,
                softcap_f, inv_softcap_f, M, N, K_pad, num_groups, eff_valid_vocab, num_ctas, 1,
                nullptr, 0, cta_vals_ptr, cta_idx_ptr);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (epilogue_mode == kInt4EpiLinear && split_k > 1) {
        const int64_t total_out = static_cast<int64_t>(M) * N;
        const unsigned int reduce_blocks = static_cast<unsigned int>((total_out + 255) / 256);
        int4_linear_splitk_reduce_kernel<<<reduce_blocks, 256, 0, stream>>>(
            cta_vals_ptr, bias_ptr, bias_code, softcap_f, inv_softcap_f,
            split_k, M, N, out_y_ptr, out_code);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (epilogue_mode == kInt4EpiArgmax) {
        int4_argmax_stage2_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            cta_vals_ptr, cta_idx_ptr, d2t_ptr, M, num_ctas,
            out_vals_ptr, out_idx_ptr, out_idx_is_i32);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (epilogue_mode == kInt4EpiTopK16) {
        if (top_k <= 16) {
            int4_topk16_stage2_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                cta_vals_ptr, cta_idx_ptr, d2t_ptr, M, num_ctas * 16, top_k,
                out_vals_ptr, out_idx_ptr, out_idx_is_i32);
        } else {
            int4_topk_radix_stage2_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                cta_vals_ptr, cta_idx_ptr, d2t_ptr, M, num_ctas * 16, top_k,
                out_vals_ptr, out_idx_ptr, out_idx_is_i32);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

// Kernel B: Fused DFlash2 grouped dynamic causal conv (+ optional residual add).
template <typename T>
__global__ void __launch_bounds__(256) dflash2_grouped_dynamic_conv_kernel(
    const T* __restrict__ hidden,
    int64_t h_sb,
    int64_t h_sl,
    const T* __restrict__ dyn,
    int64_t dyn_sb,
    int64_t dyn_sl,
    int64_t dyn_soff,
    int64_t dyn_sg,
    const void* __restrict__ base_ptr,
    int base_dtype_code,
    const T* __restrict__ residual,
    int64_t res_sb,
    int64_t res_sl,
    T* __restrict__ out,
    int32_t B,
    int32_t L,
    int32_t H,
    int32_t K_conv,
    int32_t group_size) {
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t b = static_cast<int32_t>(blockIdx.z);
    if (c >= H || t >= L || b >= B) return;

    const int32_t g = c / group_size;
    float acc = (residual != nullptr)
        ? load_as_f32<T>(residual, b * res_sb + t * res_sl + c)
        : 0.0f;

    const int32_t max_off = (K_conv - 1 < t) ? (K_conv - 1) : t;
    const int64_t dyn_base = b * dyn_sb + t * dyn_sl + g * dyn_sg;
    for (int32_t off = 0; off <= max_off; ++off) {
        const float hv = load_as_f32<T>(hidden, b * h_sb + (t - off) * h_sl + c);
        const float bv = load_typed_f32(base_ptr, static_cast<int64_t>(off) * H + c, base_dtype_code);
        const float dv = load_as_f32<T>(dyn, dyn_base + off * dyn_soff);
        acc = fmaf(bv + dv, hv, acc);
    }

    store_and_round_f32<T>(out, (static_cast<int64_t>(b) * L + t) * H + c, acc);
}

// Kernel C: Single-CTA (<<<1, 128>>>) zero-sync DFlash2 candidate path selector.
__global__ void __launch_bounds__(128) dflash2_candidate_selector_kernel(
    const void* __restrict__ h_proj,
    int h_dtype_code,
    const void* __restrict__ unary_logits,
    int u_dtype_code,
    const void* __restrict__ candidates,
    bool cand_is_i32,
    const void* __restrict__ pred_cb,
    int pred_dtype_code,
    const void* __restrict__ succ_cb,
    int succ_dtype_code,
    const void* __restrict__ anchor_id_buf,
    bool anchor_is_i32,
    float temperature,
    const float* __restrict__ u_rand,
    uint64_t seed,
    int64_t* __restrict__ step_counter,
    int32_t K,
    int32_t C,
    int32_t R,
    int64_t V_cb,
    int64_t* __restrict__ out_tokens,
    float* __restrict__ out_probs,
    float* __restrict__ out_sub_probs) {
    if (blockIdx.x != 0) return;

    __shared__ int64_t s_cur_pred;
    __shared__ uint64_t s_step;
    __shared__ float s_pred_vec[kMaxSelectorRank];
    __shared__ float s_scores[kMaxSelectorCands];
    __shared__ float s_probs[kMaxSelectorCands];

    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 3;
    const int sub_lane = tid & 7;
    const int lane = tid & 31;

    if (tid == 0) {
        const int64_t a = load_id_i64(anchor_id_buf, 0, anchor_is_i32);
        s_cur_pred = (a >= 0 && a < V_cb) ? a : 0;
        s_step = (step_counter != nullptr) ? static_cast<uint64_t>(step_counter[0]) : 0ULL;
    }
    __syncthreads();

    const uint64_t step = s_step;
    const bool greedy = (temperature <= 0.0f);
    const float inv_temp = greedy ? 1.0f : (1.0f / temperature);
    const int c_aligned = (C + 15) & ~15;

    for (int32_t pos = 0; pos < K; ++pos) {
        const int64_t cur_p = s_cur_pred;
        for (int r = tid; r < R; r += 128) {
            const float pv = load_typed_f32(pred_cb, cur_p * R + r, pred_dtype_code);
            const float hv = load_typed_f32(h_proj, static_cast<int64_t>(pos) * R + r, h_dtype_code);
            s_pred_vec[r] = pv * hv;
        }
        __syncthreads();

        for (int c = sub_id; c < c_aligned; c += 16) {
            float dot = 0.0f;
            if (c < C) {
                const int64_t cid = load_id_i64(candidates, static_cast<int64_t>(pos) * C + c, cand_is_i32);
                const int64_t safe_cid = (cid >= 0 && cid < V_cb) ? cid : 0;
                const int64_t succ_base = safe_cid * R;
                for (int r = sub_lane; r < R; r += 8) {
                    dot = fmaf(s_pred_vec[r], load_typed_f32(succ_cb, succ_base + r, succ_dtype_code), dot);
                }
            }
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            if (c < C && sub_lane == 0) {
                const float uv = load_typed_f32(
                    unary_logits, static_cast<int64_t>(pos) * C + c, u_dtype_code);
                s_scores[c] = sanitize_f32(uv + dot);
            }
        }
        __syncthreads();

        if (tid < 32) {
            if (greedy) {
                float best_s = -FLT_MAX;
                int64_t best_c = INT64_MAX;
                for (int c = lane; c < C; c += 32) {
                    const float sv = s_scores[c];
                    if (sv > best_s || (sv == best_s && c < best_c)) {
                        best_s = sv;
                        best_c = c;
                    }
                }
                warp_argmax(best_s, best_c);
                const int chosen_c = static_cast<int>(__shfl_sync(0xFFFFFFFFu, best_c, 0));
                for (int c = lane; c < C; c += 32) {
                    out_sub_probs[static_cast<int64_t>(pos) * C + c] =
                        (c == chosen_c) ? 1.0f : 0.0f;
                }
                if (lane == 0) {
                    const int64_t tok = load_id_i64(
                        candidates, static_cast<int64_t>(pos) * C + chosen_c, cand_is_i32);
                    out_tokens[pos] = tok;
                    out_probs[pos] = 1.0f;
                    s_cur_pred = (tok >= 0 && tok < V_cb) ? tok : 0;
                }
            } else {
                float max_s = -FLT_MAX;
                for (int c = lane; c < C; c += 32) {
                    max_s = fmaxf(max_s, scale_f32(s_scores[c], inv_temp));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    max_s = fmaxf(max_s, __shfl_xor_sync(0xFFFFFFFFu, max_s, off));
                }
                float sum_p = 0.0f;
                for (int c = lane; c < C; c += 32) {
                    const float e = expf(scale_f32(s_scores[c], inv_temp) - max_s);
                    s_probs[c] = e;
                    sum_p += e;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_p += __shfl_xor_sync(0xFFFFFFFFu, sum_p, off);
                }
                const float inv_sum = 1.0f / fmaxf(sum_p, 1e-30f);
                for (int c = lane; c < C; c += 32) {
                    const float p = s_probs[c] * inv_sum;
                    s_probs[c] = p;
                    out_sub_probs[static_cast<int64_t>(pos) * C + c] = p;
                }
                __syncwarp();
                if (lane == 0) {
                    const float u = (u_rand != nullptr)
                        ? u_rand[pos]
                        : philox_uniform(seed, step, 0u, static_cast<uint32_t>(pos), 0u);
                    float cdf = 0.0f;
                    int chosen_c = C - 1;
                    int last_pos_c = 0;
                    for (int c = 0; c < C; ++c) {
                        const float pc = s_probs[c];
                        if (pc > 0.0f) last_pos_c = c;
                        cdf += pc;
                        if (u < cdf) {
                            chosen_c = c;
                            break;
                        }
                        if (c == C - 1) {
                            chosen_c = last_pos_c;
                        }
                    }
                    const int64_t tok = load_id_i64(
                        candidates, static_cast<int64_t>(pos) * C + chosen_c, cand_is_i32);
                    out_tokens[pos] = tok;
                    out_probs[pos] = s_probs[chosen_c];
                    s_cur_pred = (tok >= 0 && tok < V_cb) ? tok : 0;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && step_counter != nullptr && !greedy && u_rand == nullptr) {
        step_counter[0] += 1;
    }
}

// Kernel D1: Static CUDA-Graph half-split RoPE + valid context/block KV writer.
template <typename T>
__global__ void __launch_bounds__(128) dflash_rope_kv_append_kernel(
    T* __restrict__ q,
    int64_t q_sh,
    int64_t q_sb,
    const T* __restrict__ k_cat,
    int64_t k_sh,
    int64_t k_st,
    const T* __restrict__ v_cat,
    int64_t v_sh,
    int64_t v_st,
    const void* __restrict__ cos_cache,
    const void* __restrict__ sin_cache,
    int rope_dtype_code,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    const int32_t* __restrict__ state_i32,
    int32_t H_q,
    int32_t H_kv,
    int32_t BLK,
    int32_t MAX_CTX,
    int32_t D,
    int32_t kv_cap) {
    const int32_t cache_len = state_i32[0];
    const int32_t ctx_len = state_i32[1];
    const int32_t start_pos = cache_len + ctx_len;
    const int32_t half_d = D >> 1;

    const int32_t q_items = H_q * BLK;
    const int32_t item = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (item < q_items) {
        const int32_t h_q = item / BLK;
        const int32_t b = item - h_q * BLK;
        const int32_t pos = start_pos + b;
        if (pos < 0 || pos >= kv_cap) return;
        T* q_vec = q + h_q * q_sh + b * q_sb;
        const int64_t rope_base = static_cast<int64_t>(pos) * D;
        for (int32_t i = tid; i < half_d; i += 128) {
            const float x0 = load_as_f32<T>(q_vec, i);
            const float x1 = load_as_f32<T>(q_vec, i + half_d);
            const float c0 = load_typed_f32(cos_cache, rope_base + i, rope_dtype_code);
            const float s0 = load_typed_f32(sin_cache, rope_base + i, rope_dtype_code);
            const float c1 = load_typed_f32(cos_cache, rope_base + i + half_d, rope_dtype_code);
            const float s1 = load_typed_f32(sin_cache, rope_base + i + half_d, rope_dtype_code);
            store_and_round_f32<T>(q_vec, i, x0 * c0 - x1 * s0);
            store_and_round_f32<T>(q_vec, i + half_d, x1 * c1 + x0 * s1);
        }
        return;
    }

    const int32_t kv_item = item - q_items;
    const int32_t total_kv_in = MAX_CTX + BLK;
    if (kv_item >= H_kv * total_kv_in) return;

    const int32_t h_kv = kv_item / total_kv_in;
    const int32_t tok_idx = kv_item - h_kv * total_kv_in;

    // Skip unused padding slots ctx_len .. MAX_CTX - 1.
    int32_t dst_pos = -1;
    if (tok_idx < ctx_len) {
        dst_pos = cache_len + tok_idx;
    } else if (tok_idx >= MAX_CTX) {
        dst_pos = start_pos + (tok_idx - MAX_CTX);
    } else {
        return;
    }
    if (dst_pos < 0 || dst_pos >= kv_cap) return;

    const T* k_in = k_cat + h_kv * k_sh + tok_idx * k_st;
    const T* v_in = v_cat + h_kv * v_sh + tok_idx * v_st;
    const int64_t cache_off = (static_cast<int64_t>(h_kv) * kv_cap + dst_pos) * D;
    T* k_out = k_cache + cache_off;
    T* v_out = v_cache + cache_off;
    const int64_t rope_base = static_cast<int64_t>(dst_pos) * D;

    for (int32_t i = tid; i < half_d; i += 128) {
        const float k0 = load_as_f32<T>(k_in, i);
        const float k1 = load_as_f32<T>(k_in, i + half_d);
        const float c0 = load_typed_f32(cos_cache, rope_base + i, rope_dtype_code);
        const float s0 = load_typed_f32(sin_cache, rope_base + i, rope_dtype_code);
        const float c1 = load_typed_f32(cos_cache, rope_base + i + half_d, rope_dtype_code);
        const float s1 = load_typed_f32(sin_cache, rope_base + i + half_d, rope_dtype_code);
        store_and_round_f32<T>(k_out, i, k0 * c0 - k1 * s0);
        store_and_round_f32<T>(k_out, i + half_d, k1 * c1 + k0 * s1);
        v_out[i] = v_in[i];
        v_out[i + half_d] = v_in[i + half_d];
    }
}

// Kernel D2 Stage 1: Split-KV (NUM_SPLITS=16) non-causal GQA attention.
template <typename T>
__global__ void __launch_bounds__(128) dflash_gqa_split_kv_kernel(
    const T* __restrict__ q,
    int64_t q_sh,
    int64_t q_sb,
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    const int32_t* __restrict__ state_i32,
    float scale,
    int32_t sliding_window,
    int32_t H_q,
    int32_t H_kv,
    int32_t BLK,
    int32_t D,
    int32_t kv_cap,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l) {
    const int32_t b_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t h_q = static_cast<int32_t>(blockIdx.y);
    const int32_t split_id = static_cast<int32_t>(blockIdx.z);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int32_t b = b_blk * 4 + wid;
    const int32_t gqa_group = H_q / H_kv;
    const int32_t h_kv = h_q / gqa_group;

    int32_t end_pos = state_i32[0] + state_i32[1] + BLK;
    if (end_pos > kv_cap) end_pos = kv_cap;
    if (end_pos < 0) end_pos = 0;
    const int32_t win_start =
        (sliding_window > 0 && end_pos > sliding_window) ? (end_pos - sliding_window) : 0;
    const int32_t total_kv = end_pos - win_start;
    const int32_t kv_per_split = (total_kv + static_cast<int32_t>(kDFlashAttnSplits) - 1) /
                                 static_cast<int32_t>(kDFlashAttnSplits);
    const int32_t s_start = win_start + split_id * kv_per_split;
    const int32_t s_end = (s_start + kv_per_split < end_pos) ? (s_start + kv_per_split) : end_pos;

    const int64_t meta_idx = (static_cast<int64_t>(split_id) * H_q + h_q) * BLK + b;
    if (s_start >= s_end) {
        if (b < BLK && lane == 0) {
            partial_m[meta_idx] = -FLT_MAX;
            partial_l[meta_idx] = 0.0f;
        }
        return;
    }

    float q_reg[8];
    float o_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = r * 32 + lane;
        if (b < BLK && d < D) {
            q_reg[r] = load_as_f32<T>(q, h_q * q_sh + b * q_sb + d) * scale;
        } else {
            q_reg[r] = 0.0f;
        }
        o_reg[r] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    __shared__ float s_k[kDFlashKvTile][kMaxDFlashHeadDim];
    __shared__ float s_v[kDFlashKvTile][kMaxDFlashHeadDim];

    const int64_t kv_head_off = static_cast<int64_t>(h_kv) * kv_cap * D;
    const T* k_head = k_cache + kv_head_off;
    const T* v_head = v_cache + kv_head_off;

    for (int32_t t_base = s_start; t_base < s_end; t_base += kDFlashKvTile) {
        const int32_t tile_cnt =
            (t_base + kDFlashKvTile <= s_end) ? kDFlashKvTile : (s_end - t_base);
        const int32_t total_elems = tile_cnt * D;
        for (int idx = tid; idx < total_elems; idx += 128) {
            const int j = idx / D;
            const int d = idx - j * D;
            const int64_t src_off = static_cast<int64_t>(t_base + j) * D + d;
            s_k[j][d] = load_as_f32<T>(k_head, src_off);
            s_v[j][d] = load_as_f32<T>(v_head, src_off);
        }
        __syncthreads();

        if (b < BLK) {
            for (int j = 0; j < tile_cnt; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int d = r * 32 + lane;
                    if (d < D) {
                        dot = fmaf(q_reg[r], s_k[j][d], dot);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }

                if (l_i == 0.0f) {
                    m_i = dot;
                    l_i = 1.0f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int d = r * 32 + lane;
                        if (d < D) o_reg[r] = s_v[j][d];
                    }
                } else if (dot > m_i) {
                    const float alpha = expf(m_i - dot);
                    l_i = l_i * alpha + 1.0f;
                    m_i = dot;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int d = r * 32 + lane;
                        if (d < D) o_reg[r] = o_reg[r] * alpha + s_v[j][d];
                    }
                } else {
                    const float beta = expf(dot - m_i);
                    l_i += beta;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int d = r * 32 + lane;
                        if (d < D) o_reg[r] = fmaf(beta, s_v[j][d], o_reg[r]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (b < BLK) {
        const int64_t out_base = meta_idx * D;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = r * 32 + lane;
            if (d < D) {
                partial_out[out_base + d] = o_reg[r];
            }
        }
        if (lane == 0) {
            partial_m[meta_idx] = m_i;
            partial_l[meta_idx] = l_i;
        }
    }
}

// Kernel D2 Stage 2: Combine 16 KV splits and write [1, BLK, H_q * D] directly.
template <typename T>
__global__ void __launch_bounds__(128) dflash_gqa_combine_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    T* __restrict__ out,
    int32_t H_q,
    int32_t BLK,
    int32_t D) {
    const int32_t h_q = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (h_q >= H_q || b >= BLK) return;

    __shared__ float s_scale[kDFlashAttnSplits];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) {
        const int64_t stride_split = static_cast<int64_t>(H_q) * BLK;
        const int64_t hb = static_cast<int64_t>(h_q) * BLK + b;
        float ms = -FLT_MAX;
        float ls = 0.0f;
        if (tid < kDFlashAttnSplits) {
            ms = partial_m[tid * stride_split + hb];
            ls = partial_l[tid * stride_split + hb];
            if (ls <= 0.0f) ms = -FLT_MAX;
        }
        float m_max = ms;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, off));
        }
        float w = (tid < kDFlashAttnSplits && ls > 0.0f) ? expf(ms - m_max) : 0.0f;
        float l_tot = ls * w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_tot += __shfl_xor_sync(0xFFFFFFFFu, l_tot, off);
        }
        if (tid < kDFlashAttnSplits) {
            s_scale[tid] = (l_tot > 0.0f) ? (w / fmaxf(l_tot, 1e-30f)) : 0.0f;
        }
    }
    __syncthreads();

    const int64_t stride_split_d = static_cast<int64_t>(H_q) * BLK * D;
    const int64_t hb_d = (static_cast<int64_t>(h_q) * BLK + b) * D;
    const int64_t out_off = (static_cast<int64_t>(b) * H_q + h_q) * D;

    for (int d = tid; d < D; d += 128) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < kDFlashAttnSplits; ++s) {
            const float ws = s_scale[s];
            if (ws > 0.0f) {
                acc = fmaf(ws, partial_out[s * stride_split_d + hb_d + d], acc);
            }
        }
        store_and_round_f32<T>(out, out_off + d, acc);
    }
}

constexpr int kMaxTreeNodes = 16;
constexpr int kMaxTreeCands = 16;
constexpr int kMaxTreeFrontier = 256;
constexpr int kMaxRescoreSlots = 32;

__device__ __forceinline__ void dflash2_tree_expand_step(
    int tid,
    int sub_id,
    int sub_lane,
    int lane,
    int32_t parent_node,
    int32_t step_pos,
    int64_t pred_tok,
    float parent_cum_logp,
    float inv_temp,
    const void* __restrict__ h_proj,
    int h_dtype_code,
    const void* __restrict__ unary_logits,
    int u_dtype_code,
    const void* __restrict__ candidates,
    bool cand_is_i32,
    const void* __restrict__ pred_cb,
    int pred_dtype_code,
    const void* __restrict__ succ_cb,
    int succ_dtype_code,
    int32_t C,
    int32_t R,
    int64_t V_cb,
    float* s_pred_vec,
    float* s_raw_scores,
    float* s_f_score,
    int32_t* s_f_parent,
    int32_t* s_f_step,
    int64_t* s_f_tok,
    uint8_t* s_f_used,
    int32_t& s_f_cnt,
    int32_t& s_f_live) {
    const int64_t safe_pred = (pred_tok >= 0 && pred_tok < V_cb) ? pred_tok : 0;
    for (int r = tid; r < R; r += 128) {
        const float pv = load_typed_f32(pred_cb, safe_pred * R + r, pred_dtype_code);
        const float hv = load_typed_f32(h_proj, static_cast<int64_t>(step_pos) * R + r, h_dtype_code);
        s_pred_vec[r] = pv * hv;
    }
    __syncthreads();

    float dot = 0.0f;
    if (sub_id < C) {
        const int64_t cid = load_id_i64(
            candidates, static_cast<int64_t>(step_pos) * C + sub_id, cand_is_i32);
        const int64_t safe_cid = (cid >= 0 && cid < V_cb) ? cid : 0;
        const int64_t succ_base = safe_cid * R;
        for (int r = sub_lane; r < R; r += 8) {
            dot = fmaf(s_pred_vec[r], load_typed_f32(succ_cb, succ_base + r, succ_dtype_code), dot);
        }
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    if (sub_id < C && sub_lane == 0) {
        const float uv = load_typed_f32(
            unary_logits, static_cast<int64_t>(step_pos) * C + sub_id, u_dtype_code);
        s_raw_scores[sub_id] = sanitize_f32(uv + dot);
    }
    __syncthreads();

    if (tid < 32) {
        const float ec = (lane < C) ? scale_f32(s_raw_scores[lane], inv_temp) : -FLT_MAX;
        float m = ec;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        float sum_e = (lane < C) ? expf(ec - m) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
        }
        const float shift = m + logf(fmaxf(sum_e, 1e-30f));
        const int32_t base = s_f_cnt;
        if (lane < C) {
            const int64_t cand_tok = load_id_i64(
                candidates, static_cast<int64_t>(step_pos) * C + lane, cand_is_i32);
            s_f_score[base + lane] = parent_cum_logp + (ec - shift);
            s_f_parent[base + lane] = parent_node;
            s_f_step[base + lane] = step_pos;
            s_f_tok[base + lane] = cand_tok;
            s_f_used[base + lane] = 0;
        }
        __syncwarp();
        if (lane == 0) {
            s_f_cnt = base + C;
            s_f_live += C;
        }
    }
    __syncthreads();
}

// Single-CTA (<<<1, 128>>>) best-first DFlash2 lattice verify tree builder.
__global__ void __launch_bounds__(128) dflash2_selector_tree_kernel(
    const void* __restrict__ h_proj,
    int h_dtype_code,
    const void* __restrict__ unary_logits,
    int u_dtype_code,
    const void* __restrict__ candidates,
    bool cand_is_i32,
    const void* __restrict__ pred_cb,
    int pred_dtype_code,
    const void* __restrict__ succ_cb,
    int succ_dtype_code,
    const void* __restrict__ anchor_id_buf,
    bool anchor_is_i32,
    float tree_temperature,
    int32_t max_nodes,
    int32_t K,
    int32_t C,
    int32_t R,
    int64_t V_cb,
    int64_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_parent_idx,
    int32_t* __restrict__ out_pos_offsets,
    int32_t* __restrict__ out_mask_bits) {
    if (blockIdx.x != 0) return;

    __shared__ float s_pred_vec[kMaxSelectorRank];
    __shared__ float s_raw_scores[kMaxTreeCands];
    __shared__ float s_f_score[kMaxTreeFrontier];
    __shared__ int32_t s_f_parent[kMaxTreeFrontier];
    __shared__ int32_t s_f_step[kMaxTreeFrontier];
    __shared__ int64_t s_f_tok[kMaxTreeFrontier];
    __shared__ uint8_t s_f_used[kMaxTreeFrontier];
    __shared__ int32_t s_mask_bits[kMaxTreeNodes];
    __shared__ int32_t s_f_cnt;
    __shared__ int32_t s_f_live;
    __shared__ int64_t s_anchor;
    __shared__ int32_t s_expand_step;
    __shared__ int64_t s_expand_pred;
    __shared__ float s_expand_cum_logp;

    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 3;
    const int sub_lane = tid & 7;
    const int lane = tid & 31;

    if (tid == 0) {
        const int64_t anchor = load_id_i64(anchor_id_buf, 0, anchor_is_i32);
        s_anchor = anchor;
        s_f_cnt = 0;
        s_f_live = 0;
        s_mask_bits[0] = 1;
        out_tokens[0] = anchor;
        out_parent_idx[0] = -1;
        out_pos_offsets[0] = 0;
        out_mask_bits[0] = 1;
    }
    __syncthreads();

    const float inv_temp = 1.0f / fmaxf(tree_temperature, 1e-4f);
    dflash2_tree_expand_step(
        tid, sub_id, sub_lane, lane,
        0, 0, s_anchor, 0.0f, inv_temp,
        h_proj, h_dtype_code, unary_logits, u_dtype_code,
        candidates, cand_is_i32, pred_cb, pred_dtype_code, succ_cb, succ_dtype_code,
        C, R, V_cb,
        s_pred_vec, s_raw_scores, s_f_score, s_f_parent, s_f_step, s_f_tok, s_f_used,
        s_f_cnt, s_f_live);

    for (int32_t node = 1; node < max_nodes; ++node) {
        if (s_f_live == 0) {
            if (tid == 0) {
                const int32_t pad_mask = 1 | (1 << node);
                s_mask_bits[node] = pad_mask;
                out_tokens[node] = s_anchor;
                out_parent_idx[node] = 0;
                out_pos_offsets[node] = 1;
                out_mask_bits[node] = pad_mask;
                s_expand_step = K;
            }
            __syncthreads();
            continue;
        }

        if (tid < 32) {
            const int32_t f_cnt = s_f_cnt;
            float best_score = -FLT_MAX;
            int64_t best_idx = INT64_MAX;
            for (int32_t i = lane; i < f_cnt; i += 32) {
                if (s_f_used[i] != 0) continue;
                const float sv = s_f_score[i];
                if (best_idx == INT64_MAX || sv > best_score ||
                    (sv == best_score && i < best_idx)) {
                    best_score = sv;
                    best_idx = i;
                }
            }
            warp_argmax(best_score, best_idx);
            if (lane == 0) {
                const int32_t win_i = static_cast<int32_t>(best_idx);
                s_f_used[win_i] = 1;
                s_f_score[win_i] = -FLT_MAX;
                --s_f_live;
                const int32_t p = s_f_parent[win_i];
                const int32_t st = s_f_step[win_i];
                const int64_t tk = s_f_tok[win_i];
                const int32_t mask_val = s_mask_bits[p] | (1 << node);
                s_mask_bits[node] = mask_val;
                out_tokens[node] = tk;
                out_parent_idx[node] = p;
                out_pos_offsets[node] = st + 1;
                out_mask_bits[node] = mask_val;
                s_expand_step = st + 1;
                s_expand_pred = tk;
                s_expand_cum_logp = best_score;
            }
        }
        __syncthreads();

        if (s_expand_step < K) {
            dflash2_tree_expand_step(
                tid, sub_id, sub_lane, lane,
                node, s_expand_step, s_expand_pred, s_expand_cum_logp, inv_temp,
                h_proj, h_dtype_code, unary_logits, u_dtype_code,
                candidates, cand_is_i32, pred_cb, pred_dtype_code, succ_cb, succ_dtype_code,
                C, R, V_cb,
                s_pred_vec, s_raw_scores, s_f_score, s_f_parent, s_f_step, s_f_tok, s_f_used,
                s_f_cnt, s_f_live);
        }
    }
}

template <typename T>
__device__ __forceinline__ bool is_vec8_aligned(const T* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

template <typename T>
__device__ __forceinline__ void load_vec8_f32(const T* ptr, int64_t base_idx, float out[8]);

template <>
__device__ __forceinline__ void load_vec8_f32<at::BFloat16>(
    const at::BFloat16* ptr, int64_t base_idx, float out[8]) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr + base_idx));
    const float2 p0 = bf16x2_to_f2(v.x);
    const float2 p1 = bf16x2_to_f2(v.y);
    const float2 p2 = bf16x2_to_f2(v.z);
    const float2 p3 = bf16x2_to_f2(v.w);
    out[0] = p0.x;
    out[1] = p0.y;
    out[2] = p1.x;
    out[3] = p1.y;
    out[4] = p2.x;
    out[5] = p2.y;
    out[6] = p3.x;
    out[7] = p3.y;
}

template <>
__device__ __forceinline__ void load_vec8_f32<at::Half>(
    const at::Half* ptr, int64_t base_idx, float out[8]) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr + base_idx));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    out[0] = p0.x;
    out[1] = p0.y;
    out[2] = p1.x;
    out[3] = p1.y;
    out[4] = p2.x;
    out[5] = p2.y;
    out[6] = p3.x;
    out[7] = p3.y;
}

template <>
__device__ __forceinline__ void load_vec8_f32<float>(
    const float* ptr, int64_t base_idx, float out[8]) {
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(ptr + base_idx));
    const float4 f1 = __ldg(reinterpret_cast<const float4*>(ptr + base_idx + 4));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f0.z;
    out[3] = f0.w;
    out[4] = f1.x;
    out[5] = f1.y;
    out[6] = f1.z;
    out[7] = f1.w;
}

// Stage 1: Exact vectorized FP32 dot product <hidden[m], weight[id]> per candidate slot.
template <typename HType, typename WType>
__global__ void __launch_bounds__(256) two_level_bf16_rescore_stage1_kernel(
    const HType* __restrict__ hidden,
    const WType* __restrict__ weight,
    const void* __restrict__ bias,
    int bias_dtype_code,
    const void* __restrict__ cand_ids,
    bool cand_is_i32,
    const void* __restrict__ extra_ids,
    bool extra_is_i32,
    int32_t M,
    int32_t K,
    int32_t C,
    int32_t E,
    int64_t eff_valid_vocab,
    float softcap,
    float inv_softcap,
    float* __restrict__ scratch_scores,
    int64_t scratch_s_stride,
    int64_t* __restrict__ scratch_ids,
    int64_t scratch_i_stride) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    const int32_t total_slots = C + E;
    if (m >= M || s >= total_slots) return;

    int64_t id = -1;
    if (s < C) {
        id = load_id_i64(cand_ids, static_cast<int64_t>(m) * C + s, cand_is_i32);
    } else if (extra_ids != nullptr) {
        id = load_id_i64(extra_ids, static_cast<int64_t>(m) * E + (s - C), extra_is_i32);
    }

    if (id < 0 || id >= eff_valid_vocab) {
        if (threadIdx.x == 0) {
            scratch_scores[static_cast<int64_t>(m) * scratch_s_stride + s] = -FLT_MAX;
            scratch_ids[static_cast<int64_t>(m) * scratch_i_stride + s] = INT64_MAX;
        }
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const HType* h_row = hidden + static_cast<int64_t>(m) * K;
    const WType* w_row = weight + id * K;
    float acc = 0.0f;

    if ((K & 7) == 0 && is_vec8_aligned<HType>(h_row) && is_vec8_aligned<WType>(w_row)) {
        const int32_t k_vec = K >> 3;
        for (int32_t kv = tid; kv < k_vec; kv += 256) {
            const int64_t k_off = static_cast<int64_t>(kv) << 3;
            float hv[8];
            float wv[8];
            load_vec8_f32<HType>(h_row, k_off, hv);
            load_vec8_f32<WType>(w_row, k_off, wv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(hv[j], wv[j], acc);
            }
        }
    } else {
        for (int32_t k = tid; k < K; k += 256) {
            acc = fmaf(load_as_f32<HType>(h_row, k), load_as_f32<WType>(w_row, k), acc);
        }
    }

    acc = warp_sum(acc);

    __shared__ float s_warp[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();

    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
        }
        if (lane == 0) {
            if (bias != nullptr) {
                sum += load_typed_f32(bias, id, bias_dtype_code);
            }
            sum = apply_optional_softcap(sum, softcap, inv_softcap);
            scratch_scores[static_cast<int64_t>(m) * scratch_s_stride + s] = sanitize_f32(sum);
            scratch_ids[static_cast<int64_t>(m) * scratch_i_stride + s] = id;
        }
    }
}

// Stage 2: Single-warp argmax across <= 32 rescored candidates per token position.
__global__ void __launch_bounds__(32) two_level_bf16_rescore_stage2_kernel(
    const float* __restrict__ scratch_scores,
    int64_t scratch_s_stride,
    const int64_t* __restrict__ scratch_ids,
    int64_t scratch_i_stride,
    int32_t M,
    int32_t total_slots,
    int64_t* __restrict__ out_argmax) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    if (m >= M) return;

    const int lane = static_cast<int>(threadIdx.x);
    float bv = -FLT_MAX;
    int64_t bi = INT64_MAX;
    if (lane < total_slots) {
        bv = scratch_scores[static_cast<int64_t>(m) * scratch_s_stride + lane];
        bi = scratch_ids[static_cast<int64_t>(m) * scratch_i_stride + lane];
    }
    warp_argmax(bv, bi);
    if (lane == 0) {
        out_argmax[m] = (bi < INT64_MAX && bi >= 0) ? bi : 0;
    }
}

template <typename HType, typename WType>
void launch_two_level_rescore_stage1(
    const HType* hidden_ptr,
    const WType* weight_ptr,
    const void* bias_ptr,
    int bias_code,
    const void* cand_ptr,
    bool cand_is_i32,
    const void* extra_ptr,
    bool extra_is_i32,
    int32_t M,
    int32_t K,
    int32_t C,
    int32_t E,
    int64_t eff_valid_vocab,
    float softcap_f,
    float inv_softcap_f,
    float* scratch_scores_ptr,
    int64_t scratch_s_stride,
    int64_t* scratch_ids_ptr,
    int64_t scratch_i_stride,
    cudaStream_t stream) {
    dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(C + E));
    two_level_bf16_rescore_stage1_kernel<HType, WType><<<grid, 256, 0, stream>>>(
        hidden_ptr, weight_ptr, bias_ptr, bias_code,
        cand_ptr, cand_is_i32, extra_ptr, extra_is_i32,
        M, K, C, E, eff_valid_vocab, softcap_f, inv_softcap_f,
        scratch_scores_ptr, scratch_s_stride, scratch_ids_ptr, scratch_i_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void mate_cuda_int4_gemm(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor qscale,
    int64_t group_size,
    c10::optional<torch::Tensor> bias_opt,
    double softcap,
    int64_t epilogue_mode,
    int64_t valid_vocab_size,
    int64_t top_k,
    torch::Tensor x_q8_u32,
    torch::Tensor x_scale,
    torch::Tensor x_sum8,
    c10::optional<torch::Tensor> cta_vals_opt,
    c10::optional<torch::Tensor> cta_idx_opt,
    c10::optional<torch::Tensor> out_y_opt,
    c10::optional<torch::Tensor> out_vals_opt,
    c10::optional<torch::Tensor> out_idx_opt,
    c10::optional<torch::Tensor> d2t_opt) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && qscale.is_cuda(), "x, qweight, qscale must be CUDA");
    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
    TORCH_CHECK(x.stride(1) == 1, "x inner dim K must be contiguous (stride(1) == 1)");
    TORCH_CHECK(qweight.dim() == 2 && qweight.scalar_type() == torch::kUInt8 && qweight.is_contiguous(),
                "qweight must be contiguous uint8 [N, K_pad / 2]");
    TORCH_CHECK(qscale.dim() == 2 && qscale.is_contiguous(),
                "qscale must be contiguous 2D [N, K_pad / G]");
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                "group_size must be 32, 64, or 128");
    TORCH_CHECK(epilogue_mode == kInt4EpiLinear || epilogue_mode == kInt4EpiArgmax ||
                    epilogue_mode == kInt4EpiTopK16,
                "epilogue_mode must be 0 (linear), 1 (argmax), or 2 (topk16)");

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = qweight.size(0);
    const int64_t K_pad = qweight.size(1) * 2;
    const int64_t num_groups = K_pad / group_size;

    TORCH_CHECK(N > 0 && K > 0 && K_pad >= K, "invalid dimensions for mate_cuda_int4_gemm");
    TORCH_CHECK((K_pad % 32) == 0 && (K_pad % group_size) == 0,
                "K_pad must be divisible by 32 and group_size");
    TORCH_CHECK(qscale.size(0) == N && qscale.size(1) == num_groups,
                "qscale shape mismatch against [N, K_pad / group_size]");

    if (M == 0) return;

    if (epilogue_mode != kInt4EpiLinear) {
        TORCH_CHECK(M <= 16, "fused argmax/topk16 epilogue requires M <= 16");
    }
    if (epilogue_mode == kInt4EpiTopK16) {
        TORCH_CHECK(top_k >= 1 && top_k <= 256, "top_k must be in [1, 256] for EPI_TOPK16");
    }

    TORCH_CHECK(x_q8_u32.is_cuda() && x_q8_u32.is_contiguous() &&
                    (x_q8_u32.scalar_type() == torch::kInt32 || x_q8_u32.scalar_type() == torch::kUInt8),
                "x_q8_u32 must be contiguous int32 or uint8 CUDA tensor");
    TORCH_CHECK(x_q8_u32.nbytes() >= static_cast<size_t>(M * (K_pad / 4) * 4),
                "x_q8_u32 buffer too small");
    TORCH_CHECK(x_scale.is_cuda() && x_scale.scalar_type() == torch::kFloat32 &&
                    x_scale.is_contiguous() && x_scale.numel() >= M * num_groups,
                "x_scale must be contiguous float32 CUDA tensor of size >= M * num_groups");
    TORCH_CHECK(x_sum8.is_cuda() && x_sum8.scalar_type() == torch::kInt32 &&
                    x_sum8.is_contiguous() && x_sum8.numel() >= M * num_groups,
                "x_sum8 must be contiguous int32 CUDA tensor of size >= M * num_groups");

    const int qscale_code = tensor_dtype_code(qscale, "qscale");
    const void* bias_ptr = nullptr;
    int bias_code = 0;
    if (bias_opt.has_value() && bias_opt->defined() && bias_opt->numel() > 0) {
        const auto& b = *bias_opt;
        TORCH_CHECK(b.is_cuda() && b.is_contiguous() && b.numel() >= N,
                    "bias must be contiguous CUDA tensor of size >= N");
        bias_code = tensor_dtype_code(b, "bias");
        bias_ptr = b.data_ptr();
    }

    void* out_y_ptr = nullptr;
    int out_code = 0;
    float* out_vals_ptr = nullptr;
    void* out_idx_ptr = nullptr;
    bool out_idx_is_i32 = false;
    const int64_t* d2t_ptr = nullptr;

    if (epilogue_mode == kInt4EpiLinear) {
        TORCH_CHECK(out_y_opt.has_value() && out_y_opt->defined(), "out_y required for EPI_LINEAR");
        auto& oy = *out_y_opt;
        TORCH_CHECK(oy.is_cuda() && oy.is_contiguous() && oy.numel() >= M * N,
                    "out_y must be contiguous CUDA tensor of size >= M * N");
        out_code = tensor_dtype_code(oy, "out_y");
        out_y_ptr = oy.data_ptr();
    } else if (epilogue_mode == kInt4EpiArgmax) {
        TORCH_CHECK(out_idx_opt.has_value() && out_idx_opt->defined(), "out_idx required for EPI_ARGMAX");
        auto& oi = *out_idx_opt;
        TORCH_CHECK(oi.is_cuda() && oi.is_contiguous() && oi.numel() >= M &&
                        (oi.scalar_type() == torch::kInt64 || oi.scalar_type() == torch::kInt32),
                    "out_idx must be contiguous int64/int32 CUDA tensor of size >= M");
        out_idx_is_i32 = (oi.scalar_type() == torch::kInt32);
        out_idx_ptr = oi.data_ptr();
        if (out_vals_opt.has_value() && out_vals_opt->defined() && out_vals_opt->numel() > 0) {
            auto& ov = *out_vals_opt;
            TORCH_CHECK(ov.is_cuda() && ov.scalar_type() == torch::kFloat32 &&
                            ov.is_contiguous() && ov.numel() >= M,
                        "out_vals must be contiguous float32 CUDA tensor of size >= M");
            out_vals_ptr = ov.data_ptr<float>();
        }
    } else {
        TORCH_CHECK(out_vals_opt.has_value() && out_vals_opt->defined() &&
                        out_idx_opt.has_value() && out_idx_opt->defined(),
                    "out_vals and out_idx required for EPI_TOPK16");
        auto& ov = *out_vals_opt;
        auto& oi = *out_idx_opt;
        TORCH_CHECK(ov.is_cuda() && ov.scalar_type() == torch::kFloat32 &&
                        ov.is_contiguous() && ov.numel() >= M * top_k,
                    "out_vals must be contiguous float32 CUDA tensor of size >= M * top_k");
        TORCH_CHECK(oi.is_cuda() && oi.is_contiguous() && oi.numel() >= M * top_k &&
                        (oi.scalar_type() == torch::kInt64 || oi.scalar_type() == torch::kInt32),
                    "out_idx must be contiguous int64/int32 CUDA tensor of size >= M * top_k");
        out_vals_ptr = ov.data_ptr<float>();
        out_idx_is_i32 = (oi.scalar_type() == torch::kInt32);
        out_idx_ptr = oi.data_ptr();
    }
    if (epilogue_mode != kInt4EpiLinear &&
        d2t_opt.has_value() && d2t_opt->defined() && d2t_opt->numel() > 0) {
        const auto& d2t = *d2t_opt;
        TORCH_CHECK(d2t.is_cuda() && d2t.scalar_type() == torch::kInt64 &&
                        d2t.is_contiguous() && d2t.numel() >= N,
                    "d2t must be contiguous int64 CUDA tensor of size >= N");
        d2t_ptr = d2t.data_ptr<int64_t>();
    }

    int64_t split_k = 1;
    if (epilogue_mode == kInt4EpiLinear) {
        const int64_t linear_ctas = (N + 63) / 64;
        const int64_t m_blocks = (M + 15) / 16;
        const int64_t total_ctas = linear_ctas * m_blocks;
        if (M >= 2 && M <= 16 && linear_ctas < 256 && num_groups >= 16) {
            if (linear_ctas < 128 && num_groups >= 32) {
                split_k = 8;
            } else if (linear_ctas < 128) {
                split_k = 4;
            } else {
                split_k = 2;
            }
        } else if (M > 16 && M <= 32 && total_ctas < 256 && num_groups >= 16) {
            if (total_ctas < 128 && num_groups >= 32) {
                split_k = 8;
            } else if (total_ctas < 128) {
                split_k = 4;
            } else {
                split_k = 2;
            }
        }
    }

    float* cta_vals_ptr = nullptr;
    int32_t* cta_idx_ptr = nullptr;
    torch::Tensor cta_vals_fallback;
    torch::Tensor cta_idx_fallback;
    if (epilogue_mode == kInt4EpiLinear) {
        if (split_k > 1) {
            const int64_t req_split_elems = split_k * M * N;
            if (cta_vals_opt.has_value() && cta_vals_opt->defined() &&
                cta_vals_opt->is_cuda() && cta_vals_opt->scalar_type() == torch::kFloat32 &&
                cta_vals_opt->is_contiguous() && cta_vals_opt->numel() >= req_split_elems) {
                cta_vals_ptr = cta_vals_opt->data_ptr<float>();
            } else {
                cta_vals_fallback = torch::empty(
                    {split_k, M, N},
                    torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
                cta_vals_ptr = cta_vals_fallback.data_ptr<float>();
            }
        }
    } else {
        const int64_t req_ctas = (epilogue_mode == kInt4EpiArgmax) ? ((N + 63) / 64) : ((N + 255) / 256);
        const int64_t req_elems =
            M * req_ctas * ((epilogue_mode == kInt4EpiTopK16) ? 16 : 1);
        if (cta_vals_opt.has_value() && cta_vals_opt->defined()) {
            TORCH_CHECK(cta_vals_opt->is_cuda() && cta_vals_opt->scalar_type() == torch::kFloat32 &&
                            cta_vals_opt->is_contiguous() && cta_vals_opt->numel() >= req_elems,
                        "cta_vals workspace too small");
            cta_vals_ptr = cta_vals_opt->data_ptr<float>();
        } else {
            cta_vals_fallback = torch::empty(
                {req_elems}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
            cta_vals_ptr = cta_vals_fallback.data_ptr<float>();
        }
        if (cta_idx_opt.has_value() && cta_idx_opt->defined()) {
            TORCH_CHECK(cta_idx_opt->is_cuda() && cta_idx_opt->scalar_type() == torch::kInt32 &&
                            cta_idx_opt->is_contiguous() && cta_idx_opt->numel() >= req_elems,
                        "cta_idx workspace too small");
            cta_idx_ptr = cta_idx_opt->data_ptr<int32_t>();
        } else {
            cta_idx_fallback = torch::empty(
                {req_elems}, torch::TensorOptions().dtype(torch::kInt32).device(x.device()));
            cta_idx_ptr = cta_idx_fallback.data_ptr<int32_t>();
        }
    }

    const int32_t eff_valid =
        (valid_vocab_size > 0 && valid_vocab_size < N)
            ? static_cast<int32_t>(valid_vocab_size)
            : static_cast<int32_t>(N);
    const float softcap_f = (softcap > 0.0) ? static_cast<float>(softcap) : 0.0f;
    const float inv_softcap_f = (softcap > 0.0) ? static_cast<float>(1.0 / softcap) : 0.0f;

    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    uint32_t* x_q8_ptr = reinterpret_cast<uint32_t*>(x_q8_u32.data_ptr());
    float* x_sc_ptr = x_scale.data_ptr<float>();
    int32_t* x_sum8_ptr = x_sum8.data_ptr<int32_t>();
    const int32_t split_k_i32 = static_cast<int32_t>(split_k);

    if (group_size == 32) {
        launch_int4_gemm_for_group<32>(
            x, qweight, qscale, qscale_code, bias_ptr, bias_code, softcap_f, inv_softcap_f,
            epilogue_mode, static_cast<int32_t>(M), static_cast<int32_t>(N),
            static_cast<int32_t>(K), static_cast<int32_t>(K_pad), static_cast<int32_t>(num_groups),
            eff_valid, static_cast<int32_t>(top_k), split_k_i32, x_q8_ptr, x_sc_ptr, x_sum8_ptr,
            cta_vals_ptr, cta_idx_ptr, out_y_ptr, out_code, out_vals_ptr, out_idx_ptr,
            out_idx_is_i32, d2t_ptr, stream);
    } else if (group_size == 64) {
        launch_int4_gemm_for_group<64>(
            x, qweight, qscale, qscale_code, bias_ptr, bias_code, softcap_f, inv_softcap_f,
            epilogue_mode, static_cast<int32_t>(M), static_cast<int32_t>(N),
            static_cast<int32_t>(K), static_cast<int32_t>(K_pad), static_cast<int32_t>(num_groups),
            eff_valid, static_cast<int32_t>(top_k), split_k_i32, x_q8_ptr, x_sc_ptr, x_sum8_ptr,
            cta_vals_ptr, cta_idx_ptr, out_y_ptr, out_code, out_vals_ptr, out_idx_ptr,
            out_idx_is_i32, d2t_ptr, stream);
    } else {
        launch_int4_gemm_for_group<128>(
            x, qweight, qscale, qscale_code, bias_ptr, bias_code, softcap_f, inv_softcap_f,
            epilogue_mode, static_cast<int32_t>(M), static_cast<int32_t>(N),
            static_cast<int32_t>(K), static_cast<int32_t>(K_pad), static_cast<int32_t>(num_groups),
            eff_valid, static_cast<int32_t>(top_k), split_k_i32, x_q8_ptr, x_sc_ptr, x_sum8_ptr,
            cta_vals_ptr, cta_idx_ptr, out_y_ptr, out_code, out_vals_ptr, out_idx_ptr,
            out_idx_is_i32, d2t_ptr, stream);
    }
}

void mate_cuda_dflash2_grouped_dynamic_conv(
    torch::Tensor hidden,
    torch::Tensor dyn,
    torch::Tensor base_kernel,
    int64_t group_size,
    int64_t tap_idx,
    c10::optional<torch::Tensor> residual_opt,
    torch::Tensor out) {
    TORCH_CHECK(hidden.is_cuda() && dyn.is_cuda() && base_kernel.is_cuda() && out.is_cuda(),
                "hidden, dyn, base_kernel, and out must be CUDA tensors");
    TORCH_CHECK(hidden.dim() == 3 && hidden.stride(2) == 1,
                "hidden must be 3D [B, L, H] with contiguous inner dim");
    TORCH_CHECK(out.sizes() == hidden.sizes() && out.scalar_type() == hidden.scalar_type() &&
                    out.is_contiguous(),
                "out must be contiguous [B, L, H] matching hidden shape and dtype");
    TORCH_CHECK(dyn.scalar_type() == hidden.scalar_type(),
                "dyn must have the same dtype as hidden");

    const int64_t B = hidden.size(0);
    const int64_t L = hidden.size(1);
    const int64_t H = hidden.size(2);
    TORCH_CHECK(group_size > 0 && (H % group_size) == 0,
                "H must be divisible by group_size");
    const int64_t G_groups = H / group_size;

    int64_t K_conv = 0;
    const uint8_t* base_bytes = static_cast<const uint8_t*>(base_kernel.data_ptr());
    TORCH_CHECK(base_kernel.is_contiguous(), "base_kernel must be contiguous");
    const int base_code = tensor_dtype_code(base_kernel, "base_kernel");
    if (base_kernel.dim() == 3) {
        TORCH_CHECK(tap_idx >= 0 && tap_idx < base_kernel.size(0), "tap_idx out of range for base_kernel");
        K_conv = base_kernel.size(1);
        TORCH_CHECK(base_kernel.size(2) == H, "base_kernel dim 2 must equal H");
        base_bytes += static_cast<size_t>(tap_idx * K_conv * H) * base_kernel.element_size();
    } else if (base_kernel.dim() == 2) {
        K_conv = base_kernel.size(0);
        TORCH_CHECK(base_kernel.size(1) == H, "base_kernel dim 1 must equal H");
    } else {
        TORCH_CHECK(false, "base_kernel must be 2D [K_conv, H] or 3D [T_taps, K_conv, H]");
    }

    int64_t dyn_sb = 0;
    int64_t dyn_sl = 0;
    int64_t dyn_soff = 0;
    int64_t dyn_sg = 0;
    int64_t dyn_tap_off_elems = 0;
    if (dyn.dim() == 5) {
        TORCH_CHECK(dyn.size(0) == B && dyn.size(1) == L && tap_idx >= 0 &&
                        tap_idx < dyn.size(2) && dyn.size(3) == K_conv && dyn.size(4) == G_groups,
                    "5D dyn shape mismatch against [B, L, T_taps, K_conv, G_groups]");
        dyn_sb = dyn.stride(0);
        dyn_sl = dyn.stride(1);
        dyn_tap_off_elems = tap_idx * dyn.stride(2);
        dyn_soff = dyn.stride(3);
        dyn_sg = dyn.stride(4);
    } else if (dyn.dim() == 4) {
        TORCH_CHECK(dyn.size(0) == B && dyn.size(1) == L &&
                        dyn.size(2) == K_conv && dyn.size(3) == G_groups,
                    "4D dyn shape mismatch against [B, L, K_conv, G_groups]");
        dyn_sb = dyn.stride(0);
        dyn_sl = dyn.stride(1);
        dyn_soff = dyn.stride(2);
        dyn_sg = dyn.stride(3);
    } else {
        TORCH_CHECK(false, "dyn must be 4D or 5D");
    }

    const void* res_raw = nullptr;
    int64_t res_sb = 0;
    int64_t res_sl = 0;
    if (residual_opt.has_value() && residual_opt->defined() && residual_opt->numel() > 0) {
        const auto& res = *residual_opt;
        TORCH_CHECK(res.is_cuda() && res.sizes() == hidden.sizes() &&
                        res.scalar_type() == hidden.scalar_type() && res.stride(2) == 1,
                    "residual must match hidden shape/dtype with contiguous inner dim");
        res_raw = res.data_ptr();
        res_sb = res.stride(0);
        res_sl = res.stride(1);
    }

    if (B == 0 || L == 0 || H == 0) return;

    c10::cuda::CUDAGuard guard(hidden.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid(
        static_cast<unsigned int>((H + 255) / 256),
        static_cast<unsigned int>(L),
        static_cast<unsigned int>(B));
    dim3 block(256);

    if (hidden.scalar_type() == torch::kBFloat16) {
        dflash2_grouped_dynamic_conv_kernel<at::BFloat16><<<grid, block, 0, stream>>>(
            hidden.data_ptr<at::BFloat16>(), hidden.stride(0), hidden.stride(1),
            dyn.data_ptr<at::BFloat16>() + dyn_tap_off_elems, dyn_sb, dyn_sl, dyn_soff, dyn_sg,
            base_bytes, base_code, static_cast<const at::BFloat16*>(res_raw), res_sb, res_sl,
            out.data_ptr<at::BFloat16>(), static_cast<int32_t>(B), static_cast<int32_t>(L),
            static_cast<int32_t>(H), static_cast<int32_t>(K_conv), static_cast<int32_t>(group_size));
    } else if (hidden.scalar_type() == torch::kFloat16) {
        dflash2_grouped_dynamic_conv_kernel<at::Half><<<grid, block, 0, stream>>>(
            hidden.data_ptr<at::Half>(), hidden.stride(0), hidden.stride(1),
            dyn.data_ptr<at::Half>() + dyn_tap_off_elems, dyn_sb, dyn_sl, dyn_soff, dyn_sg,
            base_bytes, base_code, static_cast<const at::Half*>(res_raw), res_sb, res_sl,
            out.data_ptr<at::Half>(), static_cast<int32_t>(B), static_cast<int32_t>(L),
            static_cast<int32_t>(H), static_cast<int32_t>(K_conv), static_cast<int32_t>(group_size));
    } else if (hidden.scalar_type() == torch::kFloat32) {
        dflash2_grouped_dynamic_conv_kernel<float><<<grid, block, 0, stream>>>(
            hidden.data_ptr<float>(), hidden.stride(0), hidden.stride(1),
            dyn.data_ptr<float>() + dyn_tap_off_elems, dyn_sb, dyn_sl, dyn_soff, dyn_sg,
            base_bytes, base_code, static_cast<const float*>(res_raw), res_sb, res_sl,
            out.data_ptr<float>(), static_cast<int32_t>(B), static_cast<int32_t>(L),
            static_cast<int32_t>(H), static_cast<int32_t>(K_conv), static_cast<int32_t>(group_size));
    } else {
        TORCH_CHECK(false, "unsupported hidden dtype for mate_cuda_dflash2_grouped_dynamic_conv");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_dflash2_candidate_selector(
    torch::Tensor h_proj,
    torch::Tensor unary_logits,
    torch::Tensor candidates,
    torch::Tensor pred_codebook,
    torch::Tensor succ_codebook,
    torch::Tensor anchor_id_buf,
    double temperature,
    c10::optional<torch::Tensor> u_rand_opt,
    int64_t seed,
    c10::optional<torch::Tensor> step_counter_opt,
    torch::Tensor out_tokens,
    torch::Tensor out_probs,
    torch::Tensor out_sub_probs) {
    TORCH_CHECK(h_proj.is_cuda() && unary_logits.is_cuda() && candidates.is_cuda() &&
                    pred_codebook.is_cuda() && succ_codebook.is_cuda() && anchor_id_buf.is_cuda() &&
                    out_tokens.is_cuda() && out_probs.is_cuda() && out_sub_probs.is_cuda(),
                "all tensors in mate_cuda_dflash2_candidate_selector must be CUDA");
    TORCH_CHECK(h_proj.is_contiguous() && unary_logits.is_contiguous() && candidates.is_contiguous() &&
                    pred_codebook.is_contiguous() && succ_codebook.is_contiguous() &&
                    out_tokens.is_contiguous() && out_probs.is_contiguous() && out_sub_probs.is_contiguous(),
                "inputs and outputs in mate_cuda_dflash2_candidate_selector must be contiguous");

    TORCH_CHECK((h_proj.dim() == 2) || (h_proj.dim() == 3 && h_proj.size(0) == 1),
                "h_proj must be [K, R] or [1, K, R]");
    const int64_t K = (h_proj.dim() == 3) ? h_proj.size(1) : h_proj.size(0);
    const int64_t R = h_proj.size(-1);
    TORCH_CHECK((unary_logits.dim() == 2) || (unary_logits.dim() == 3 && unary_logits.size(0) == 1),
                "unary_logits must be [K, C] or [1, K, C]");
    const int64_t C = unary_logits.size(-1);
    TORCH_CHECK(unary_logits.numel() == K * C && candidates.numel() == K * C,
                "unary_logits and candidates must have K * C elements");
    TORCH_CHECK(K >= 0 && K <= 16 && C >= 1 && C <= kMaxSelectorCands && R >= 1 && R <= kMaxSelectorRank,
                "DFlash2 selector bounds exceeded (require K <= 16, C <= 64, R <= 1024)");
    TORCH_CHECK(pred_codebook.dim() == 2 && succ_codebook.dim() == 2 &&
                    pred_codebook.size(1) == R && succ_codebook.size(1) == R &&
                    pred_codebook.size(0) == succ_codebook.size(0) && pred_codebook.size(0) > 0,
                "codebooks must have shape [V_cb, R]");
    TORCH_CHECK(candidates.scalar_type() == torch::kInt64 || candidates.scalar_type() == torch::kInt32,
                "candidates must be int64 or int32");
    TORCH_CHECK((anchor_id_buf.scalar_type() == torch::kInt64 || anchor_id_buf.scalar_type() == torch::kInt32) &&
                    anchor_id_buf.numel() >= 1,
                "anchor_id_buf must be int64 or int32 with >= 1 element");
    TORCH_CHECK(out_tokens.scalar_type() == torch::kInt64 && out_tokens.numel() >= K,
                "out_tokens must be int64 with >= K elements");
    TORCH_CHECK(out_probs.scalar_type() == torch::kFloat32 && out_probs.numel() >= K,
                "out_probs must be float32 with >= K elements");
    TORCH_CHECK(out_sub_probs.scalar_type() == torch::kFloat32 && out_sub_probs.numel() >= K * C,
                "out_sub_probs must be float32 with >= K * C elements");

    if (K == 0) return;

    const float* u_rand_ptr = nullptr;
    if (u_rand_opt.has_value() && u_rand_opt->defined() && u_rand_opt->numel() > 0) {
        const auto& ur = *u_rand_opt;
        TORCH_CHECK(ur.is_cuda() && ur.scalar_type() == torch::kFloat32 &&
                        ur.is_contiguous() && ur.numel() >= K,
                    "u_rand must be contiguous float32 CUDA tensor of size >= K");
        u_rand_ptr = ur.data_ptr<float>();
    }

    int64_t* step_ptr = nullptr;
    if (step_counter_opt.has_value() && step_counter_opt->defined() && step_counter_opt->numel() > 0) {
        auto& sc = *step_counter_opt;
        TORCH_CHECK(sc.is_cuda() && sc.scalar_type() == torch::kInt64 && sc.is_contiguous(),
                    "step_counter must be contiguous int64 CUDA tensor");
        step_ptr = sc.data_ptr<int64_t>();
    }

    const int h_code = tensor_dtype_code(h_proj, "h_proj");
    const int u_code = tensor_dtype_code(unary_logits, "unary_logits");
    const int pred_code = tensor_dtype_code(pred_codebook, "pred_codebook");
    const int succ_code = tensor_dtype_code(succ_codebook, "succ_codebook");

    c10::cuda::CUDAGuard guard(h_proj.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dflash2_candidate_selector_kernel<<<1, 128, 0, stream>>>(
        h_proj.data_ptr(),
        h_code,
        unary_logits.data_ptr(),
        u_code,
        candidates.data_ptr(),
        candidates.scalar_type() == torch::kInt32,
        pred_codebook.data_ptr(),
        pred_code,
        succ_codebook.data_ptr(),
        succ_code,
        anchor_id_buf.data_ptr(),
        anchor_id_buf.scalar_type() == torch::kInt32,
        static_cast<float>(temperature),
        u_rand_ptr,
        static_cast<uint64_t>(seed),
        step_ptr,
        static_cast<int32_t>(K),
        static_cast<int32_t>(C),
        static_cast<int32_t>(R),
        pred_codebook.size(0),
        out_tokens.data_ptr<int64_t>(),
        out_probs.data_ptr<float>(),
        out_sub_probs.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_dflash_rope_kv_append(
    torch::Tensor q,
    torch::Tensor k_cat,
    torch::Tensor v_cat,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor state_i32,
    int64_t max_ctx) {
    TORCH_CHECK(q.is_cuda() && k_cat.is_cuda() && v_cat.is_cuda() &&
                    cos_cache.is_cuda() && sin_cache.is_cuda() &&
                    k_cache.is_cuda() && v_cache.is_cuda() && state_i32.is_cuda(),
                "all tensors in mate_cuda_dflash_rope_kv_append must be CUDA");
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.stride(3) == 1,
                "q must be 4D [1, H_q, BLK, D] with contiguous head_dim");
    TORCH_CHECK(k_cat.dim() == 4 && k_cat.size(0) == 1 && k_cat.stride(3) == 1 &&
                    v_cat.dim() == 4 && v_cat.sizes() == k_cat.sizes() && v_cat.stride(3) == 1,
                "k_cat and v_cat must be 4D [1, H_kv, MAX_CTX + BLK, D] with contiguous head_dim");
    TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(0) == 1 && k_cache.is_contiguous() &&
                    v_cache.sizes() == k_cache.sizes() && v_cache.is_contiguous(),
                "k_cache and v_cache must be contiguous 4D [1, H_kv, kv_cap, D]");
    TORCH_CHECK(q.scalar_type() == k_cat.scalar_type() && q.scalar_type() == v_cat.scalar_type() &&
                    q.scalar_type() == k_cache.scalar_type() && q.scalar_type() == v_cache.scalar_type(),
                "q, k_cat, v_cat, k_cache, v_cache must share the same floating-point dtype");
    TORCH_CHECK(cos_cache.dim() == 2 && sin_cache.sizes() == cos_cache.sizes() &&
                    cos_cache.is_contiguous() && sin_cache.is_contiguous() &&
                    cos_cache.scalar_type() == sin_cache.scalar_type(),
                "cos_cache and sin_cache must be contiguous [kv_cap, D] with matching dtype");
    TORCH_CHECK(state_i32.scalar_type() == torch::kInt32 && state_i32.is_contiguous() &&
                    state_i32.numel() >= 2,
                "state_i32 must be contiguous int32 CUDA tensor of size >= 2");

    const int64_t H_q = q.size(1);
    const int64_t BLK = q.size(2);
    const int64_t D = q.size(3);
    const int64_t H_kv = k_cat.size(1);
    const int64_t kv_cap = k_cache.size(2);

    TORCH_CHECK(D > 0 && (D % 2) == 0, "head_dim D must be positive and even");
    TORCH_CHECK(max_ctx >= 0 && k_cat.size(2) == max_ctx + BLK && k_cat.size(3) == D,
                "k_cat shape must be [1, H_kv, max_ctx + BLK, D]");
    TORCH_CHECK(k_cache.size(1) == H_kv && k_cache.size(3) == D &&
                    cos_cache.size(0) >= kv_cap && cos_cache.size(1) == D,
                "k_cache / rope cache dimension mismatch");

    const int rope_code = tensor_dtype_code(cos_cache, "cos_cache");
    const unsigned int total_blocks = static_cast<unsigned int>(H_q * BLK + H_kv * (max_ctx + BLK));
    if (total_blocks == 0) return;

    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (q.scalar_type() == torch::kBFloat16) {
        dflash_rope_kv_append_kernel<at::BFloat16><<<total_blocks, 128, 0, stream>>>(
            q.data_ptr<at::BFloat16>(), q.stride(1), q.stride(2),
            k_cat.data_ptr<at::BFloat16>(), k_cat.stride(1), k_cat.stride(2),
            v_cat.data_ptr<at::BFloat16>(), v_cat.stride(1), v_cat.stride(2),
            cos_cache.data_ptr(), sin_cache.data_ptr(), rope_code,
            k_cache.data_ptr<at::BFloat16>(), v_cache.data_ptr<at::BFloat16>(),
            state_i32.data_ptr<int32_t>(), static_cast<int32_t>(H_q), static_cast<int32_t>(H_kv),
            static_cast<int32_t>(BLK), static_cast<int32_t>(max_ctx),
            static_cast<int32_t>(D), static_cast<int32_t>(kv_cap));
    } else if (q.scalar_type() == torch::kFloat16) {
        dflash_rope_kv_append_kernel<at::Half><<<total_blocks, 128, 0, stream>>>(
            q.data_ptr<at::Half>(), q.stride(1), q.stride(2),
            k_cat.data_ptr<at::Half>(), k_cat.stride(1), k_cat.stride(2),
            v_cat.data_ptr<at::Half>(), v_cat.stride(1), v_cat.stride(2),
            cos_cache.data_ptr(), sin_cache.data_ptr(), rope_code,
            k_cache.data_ptr<at::Half>(), v_cache.data_ptr<at::Half>(),
            state_i32.data_ptr<int32_t>(), static_cast<int32_t>(H_q), static_cast<int32_t>(H_kv),
            static_cast<int32_t>(BLK), static_cast<int32_t>(max_ctx),
            static_cast<int32_t>(D), static_cast<int32_t>(kv_cap));
    } else if (q.scalar_type() == torch::kFloat32) {
        dflash_rope_kv_append_kernel<float><<<total_blocks, 128, 0, stream>>>(
            q.data_ptr<float>(), q.stride(1), q.stride(2),
            k_cat.data_ptr<float>(), k_cat.stride(1), k_cat.stride(2),
            v_cat.data_ptr<float>(), v_cat.stride(1), v_cat.stride(2),
            cos_cache.data_ptr(), sin_cache.data_ptr(), rope_code,
            k_cache.data_ptr<float>(), v_cache.data_ptr<float>(),
            state_i32.data_ptr<int32_t>(), static_cast<int32_t>(H_q), static_cast<int32_t>(H_kv),
            static_cast<int32_t>(BLK), static_cast<int32_t>(max_ctx),
            static_cast<int32_t>(D), static_cast<int32_t>(kv_cap));
    } else {
        TORCH_CHECK(false, "unsupported dtype for mate_cuda_dflash_rope_kv_append");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_dflash_gqa_attn(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor state_i32,
    double scale,
    int64_t sliding_window,
    torch::Tensor partial_out,
    torch::Tensor partial_m,
    torch::Tensor partial_l,
    torch::Tensor out) {
    TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() && state_i32.is_cuda() &&
                    partial_out.is_cuda() && partial_m.is_cuda() && partial_l.is_cuda() && out.is_cuda(),
                "all tensors in mate_cuda_dflash_gqa_attn must be CUDA");
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.stride(3) == 1,
                "q must be 4D [1, H_q, BLK, D] with contiguous head_dim");
    TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(0) == 1 && k_cache.is_contiguous() &&
                    v_cache.sizes() == k_cache.sizes() && v_cache.is_contiguous(),
                "k_cache and v_cache must be contiguous 4D [1, H_kv, kv_cap, D]");
    TORCH_CHECK(q.scalar_type() == k_cache.scalar_type() && q.scalar_type() == v_cache.scalar_type() &&
                    q.scalar_type() == out.scalar_type(),
                "q, k_cache, v_cache, and out must share the same dtype");
    TORCH_CHECK(state_i32.scalar_type() == torch::kInt32 && state_i32.is_contiguous() &&
                    state_i32.numel() >= 2,
                "state_i32 must be contiguous int32 CUDA tensor of size >= 2");

    const int64_t H_q = q.size(1);
    const int64_t BLK = q.size(2);
    const int64_t D = q.size(3);
    const int64_t H_kv = k_cache.size(1);
    const int64_t kv_cap = k_cache.size(2);

    TORCH_CHECK(H_q > 0 && H_kv > 0 && (H_q % H_kv) == 0, "H_q must be divisible by H_kv");
    TORCH_CHECK(BLK > 0 && D > 0 && D <= kMaxDFlashHeadDim && k_cache.size(3) == D,
                "invalid BLK or D (require 0 < D <= 256)");
    TORCH_CHECK(out.dim() == 3 && out.size(0) == 1 && out.size(1) == BLK &&
                    out.size(2) == H_q * D && out.is_contiguous(),
                "out must be contiguous [1, BLK, H_q * D]");

    const int64_t req_meta = kDFlashAttnSplits * H_q * BLK;
    TORCH_CHECK(partial_out.scalar_type() == torch::kFloat32 && partial_out.is_contiguous() &&
                    partial_out.numel() >= req_meta * D,
                "partial_out must be contiguous float32 of size >= 16 * H_q * BLK * D");
    TORCH_CHECK(partial_m.scalar_type() == torch::kFloat32 && partial_m.is_contiguous() &&
                    partial_m.numel() >= req_meta,
                "partial_m must be contiguous float32 of size >= 16 * H_q * BLK");
    TORCH_CHECK(partial_l.scalar_type() == torch::kFloat32 && partial_l.is_contiguous() &&
                    partial_l.numel() >= req_meta,
                "partial_l must be contiguous float32 of size >= 16 * H_q * BLK");

    const int32_t sw_i32 = (sliding_window > 0) ? static_cast<int32_t>(sliding_window) : 0;
    const float scale_f = static_cast<float>(scale);

    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid_s1(
        static_cast<unsigned int>((BLK + 3) / 4),
        static_cast<unsigned int>(H_q),
        static_cast<unsigned int>(kDFlashAttnSplits));
    dim3 grid_s2(static_cast<unsigned int>(H_q), static_cast<unsigned int>(BLK));

    if (q.scalar_type() == torch::kBFloat16) {
        dflash_gqa_split_kv_kernel<at::BFloat16><<<grid_s1, 128, 0, stream>>>(
            q.data_ptr<at::BFloat16>(), q.stride(1), q.stride(2),
            k_cache.data_ptr<at::BFloat16>(), v_cache.data_ptr<at::BFloat16>(),
            state_i32.data_ptr<int32_t>(), scale_f, sw_i32,
            static_cast<int32_t>(H_q), static_cast<int32_t>(H_kv),
            static_cast<int32_t>(BLK), static_cast<int32_t>(D), static_cast<int32_t>(kv_cap),
            partial_out.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dflash_gqa_combine_kernel<at::BFloat16><<<grid_s2, 128, 0, stream>>>(
            partial_out.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
            out.data_ptr<at::BFloat16>(), static_cast<int32_t>(H_q),
            static_cast<int32_t>(BLK), static_cast<int32_t>(D));
    } else if (q.scalar_type() == torch::kFloat16) {
        dflash_gqa_split_kv_kernel<at::Half><<<grid_s1, 128, 0, stream>>>(
            q.data_ptr<at::Half>(), q.stride(1), q.stride(2),
            k_cache.data_ptr<at::Half>(), v_cache.data_ptr<at::Half>(),
            state_i32.data_ptr<int32_t>(), scale_f, sw_i32,
            static_cast<int32_t>(H_q), static_cast<int32_t>(H_kv),
            static_cast<int32_t>(BLK), static_cast<int32_t>(D), static_cast<int32_t>(kv_cap),
            partial_out.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dflash_gqa_combine_kernel<at::Half><<<grid_s2, 128, 0, stream>>>(
            partial_out.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
            out.data_ptr<at::Half>(), static_cast<int32_t>(H_q),
            static_cast<int32_t>(BLK), static_cast<int32_t>(D));
    } else if (q.scalar_type() == torch::kFloat32) {
        dflash_gqa_split_kv_kernel<float><<<grid_s1, 128, 0, stream>>>(
            q.data_ptr<float>(), q.stride(1), q.stride(2),
            k_cache.data_ptr<float>(), v_cache.data_ptr<float>(),
            state_i32.data_ptr<int32_t>(), scale_f, sw_i32,
            static_cast<int32_t>(H_q), static_cast<int32_t>(H_kv),
            static_cast<int32_t>(BLK), static_cast<int32_t>(D), static_cast<int32_t>(kv_cap),
            partial_out.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dflash_gqa_combine_kernel<float><<<grid_s2, 128, 0, stream>>>(
            partial_out.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
            out.data_ptr<float>(), static_cast<int32_t>(H_q),
            static_cast<int32_t>(BLK), static_cast<int32_t>(D));
    } else {
        TORCH_CHECK(false, "unsupported dtype for mate_cuda_dflash_gqa_attn");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_dflash2_selector_tree(
    torch::Tensor h_proj,
    torch::Tensor unary_logits,
    torch::Tensor candidates,
    torch::Tensor pred_codebook,
    torch::Tensor succ_codebook,
    torch::Tensor anchor_id_buf,
    double tree_temperature,
    int64_t max_nodes,
    torch::Tensor out_tokens,
    torch::Tensor out_parent_idx,
    torch::Tensor out_pos_offsets,
    torch::Tensor out_mask_bits) {
    TORCH_CHECK(h_proj.is_cuda() && unary_logits.is_cuda() && candidates.is_cuda() &&
                    pred_codebook.is_cuda() && succ_codebook.is_cuda() && anchor_id_buf.is_cuda() &&
                    out_tokens.is_cuda() && out_parent_idx.is_cuda() &&
                    out_pos_offsets.is_cuda() && out_mask_bits.is_cuda(),
                "all tensors in mate_cuda_dflash2_selector_tree must be CUDA");
    TORCH_CHECK(h_proj.is_contiguous() && unary_logits.is_contiguous() && candidates.is_contiguous() &&
                    pred_codebook.is_contiguous() && succ_codebook.is_contiguous() &&
                    out_tokens.is_contiguous() && out_parent_idx.is_contiguous() &&
                    out_pos_offsets.is_contiguous() && out_mask_bits.is_contiguous(),
                "inputs and outputs in mate_cuda_dflash2_selector_tree must be contiguous");

    TORCH_CHECK((h_proj.dim() == 2) || (h_proj.dim() == 3 && h_proj.size(0) == 1),
                "h_proj must be [K, R] or [1, K, R]");
    const int64_t K = (h_proj.dim() == 3) ? h_proj.size(1) : h_proj.size(0);
    const int64_t R = h_proj.size(-1);
    TORCH_CHECK((unary_logits.dim() == 2) || (unary_logits.dim() == 3 && unary_logits.size(0) == 1),
                "unary_logits must be [K, C] or [1, K, C]");
    const int64_t C = unary_logits.size(-1);
    TORCH_CHECK(unary_logits.numel() == K * C && candidates.numel() == K * C,
                "unary_logits and candidates must have K * C elements");
    TORCH_CHECK(K >= 1 && K <= 15 && C >= 1 && C <= kMaxTreeCands && R >= 1 && R <= kMaxSelectorRank,
                "DFlash2 tree selector bounds exceeded (require 1 <= K <= 15, 1 <= C <= 16, 1 <= R <= 1024)");
    TORCH_CHECK(max_nodes >= 2 && max_nodes <= kMaxTreeNodes,
                "max_nodes must be in [2, 16]");
    TORCH_CHECK(tree_temperature > 0.0, "tree_temperature must be > 0");
    TORCH_CHECK(pred_codebook.dim() == 2 && succ_codebook.dim() == 2 &&
                    pred_codebook.size(1) == R && succ_codebook.size(1) == R &&
                    pred_codebook.size(0) == succ_codebook.size(0) && pred_codebook.size(0) > 0,
                "codebooks must have shape [V_cb, R]");
    TORCH_CHECK(candidates.scalar_type() == torch::kInt64 || candidates.scalar_type() == torch::kInt32,
                "candidates must be int64 or int32");
    TORCH_CHECK((anchor_id_buf.scalar_type() == torch::kInt64 || anchor_id_buf.scalar_type() == torch::kInt32) &&
                    anchor_id_buf.numel() >= 1,
                "anchor_id_buf must be int64 or int32 with >= 1 element");
    TORCH_CHECK(out_tokens.scalar_type() == torch::kInt64 && out_tokens.numel() >= max_nodes,
                "out_tokens must be int64 with >= max_nodes elements");
    TORCH_CHECK(out_parent_idx.scalar_type() == torch::kInt32 && out_parent_idx.numel() >= max_nodes,
                "out_parent_idx must be int32 with >= max_nodes elements");
    TORCH_CHECK(out_pos_offsets.scalar_type() == torch::kInt32 && out_pos_offsets.numel() >= max_nodes,
                "out_pos_offsets must be int32 with >= max_nodes elements");
    TORCH_CHECK(out_mask_bits.scalar_type() == torch::kInt32 && out_mask_bits.numel() >= max_nodes,
                "out_mask_bits must be int32 with >= max_nodes elements");

    const int h_code = tensor_dtype_code(h_proj, "h_proj");
    const int u_code = tensor_dtype_code(unary_logits, "unary_logits");
    const int pred_code = tensor_dtype_code(pred_codebook, "pred_codebook");
    const int succ_code = tensor_dtype_code(succ_codebook, "succ_codebook");

    c10::cuda::CUDAGuard guard(h_proj.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dflash2_selector_tree_kernel<<<1, 128, 0, stream>>>(
        h_proj.data_ptr(),
        h_code,
        unary_logits.data_ptr(),
        u_code,
        candidates.data_ptr(),
        candidates.scalar_type() == torch::kInt32,
        pred_codebook.data_ptr(),
        pred_code,
        succ_codebook.data_ptr(),
        succ_code,
        anchor_id_buf.data_ptr(),
        anchor_id_buf.scalar_type() == torch::kInt32,
        static_cast<float>(tree_temperature),
        static_cast<int32_t>(max_nodes),
        static_cast<int32_t>(K),
        static_cast<int32_t>(C),
        static_cast<int32_t>(R),
        pred_codebook.size(0),
        out_tokens.data_ptr<int64_t>(),
        out_parent_idx.data_ptr<int32_t>(),
        out_pos_offsets.data_ptr<int32_t>(),
        out_mask_bits.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_two_level_bf16_rescore(
    torch::Tensor hidden,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor cand_ids,
    c10::optional<torch::Tensor> extra_ids_opt,
    int64_t valid_vocab_size,
    double softcap,
    torch::Tensor scratch_scores,
    torch::Tensor scratch_ids,
    torch::Tensor out_argmax) {
    TORCH_CHECK(hidden.is_cuda() && weight.is_cuda() && cand_ids.is_cuda() &&
                    scratch_scores.is_cuda() && scratch_ids.is_cuda() && out_argmax.is_cuda(),
                "hidden, weight, cand_ids, scratch_scores, scratch_ids, and out_argmax must be CUDA");
    TORCH_CHECK(hidden.is_contiguous() && weight.is_contiguous() && cand_ids.is_contiguous() &&
                    scratch_scores.is_contiguous() && scratch_ids.is_contiguous() &&
                    out_argmax.is_contiguous(),
                "tensors in mate_cuda_two_level_bf16_rescore must be contiguous");
    TORCH_CHECK(hidden.dim() == 2 && weight.dim() == 2,
                "hidden must be [M, K] and weight must be [V, K]");

    const int64_t M = hidden.size(0);
    const int64_t K = hidden.size(1);
    const int64_t V = weight.size(0);
    TORCH_CHECK(M >= 0 && M <= 16 && K > 0 && V > 0 && weight.size(1) == K,
                "invalid dimensions for mate_cuda_two_level_bf16_rescore (require M <= 16, weight [V, K])");
    TORCH_CHECK(weight.scalar_type() == torch::kBFloat16 || weight.scalar_type() == torch::kFloat16,
                "weight must have bfloat16 or float16 dtype");
    TORCH_CHECK(cand_ids.dim() == 2 && cand_ids.size(0) == M &&
                    cand_ids.size(1) >= 1 && cand_ids.size(1) <= 16,
                "cand_ids must have shape [M, C] with 1 <= C <= 16");
    TORCH_CHECK(cand_ids.scalar_type() == torch::kInt64 || cand_ids.scalar_type() == torch::kInt32,
                "cand_ids must be int64 or int32");

    int64_t E = 0;
    const void* extra_ptr = nullptr;
    bool extra_is_i32 = false;
    if (extra_ids_opt.has_value() && extra_ids_opt->defined() && extra_ids_opt->numel() > 0) {
        const auto& ex = *extra_ids_opt;
        TORCH_CHECK(ex.is_cuda() && ex.is_contiguous() && ex.dim() == 2 &&
                        ex.size(0) == M && ex.size(1) <= 16,
                    "extra_ids must be contiguous CUDA [M, E] with E <= 16");
        TORCH_CHECK(ex.scalar_type() == torch::kInt64 || ex.scalar_type() == torch::kInt32,
                    "extra_ids must be int64 or int32");
        E = ex.size(1);
        extra_ptr = ex.data_ptr();
        extra_is_i32 = (ex.scalar_type() == torch::kInt32);
    }

    const void* bias_ptr = nullptr;
    int bias_code = 0;
    if (bias_opt.has_value() && bias_opt->defined() && bias_opt->numel() > 0) {
        const auto& b = *bias_opt;
        TORCH_CHECK(b.is_cuda() && b.is_contiguous() && b.numel() >= V,
                    "bias must be contiguous CUDA tensor of size >= V");
        bias_code = tensor_dtype_code(b, "bias");
        bias_ptr = b.data_ptr();
    }

    TORCH_CHECK(out_argmax.scalar_type() == torch::kInt64 && out_argmax.numel() >= M,
                "out_argmax must be int64 with >= M elements");

    if (M == 0) return;

    const int64_t C = cand_ids.size(1);
    const int64_t total_slots = C + E;
    TORCH_CHECK(total_slots >= 1 && total_slots <= kMaxRescoreSlots,
                "total candidate slots C + E must be in [1, 32]");

    TORCH_CHECK(scratch_scores.scalar_type() == torch::kFloat32,
                "scratch_scores must have float32 dtype");
    TORCH_CHECK(scratch_ids.scalar_type() == torch::kInt64,
                "scratch_ids must have int64 dtype");

    int64_t scratch_s_stride = kMaxRescoreSlots;
    if (scratch_scores.dim() == 2) {
        TORCH_CHECK(scratch_scores.size(0) >= M && scratch_scores.size(1) >= total_slots,
                    "scratch_scores shape too small for [M, C + E]");
        scratch_s_stride = scratch_scores.size(1);
    } else {
        TORCH_CHECK(scratch_scores.numel() >= M * kMaxRescoreSlots,
                    "scratch_scores must have >= M * 32 elements");
    }

    int64_t scratch_i_stride = kMaxRescoreSlots;
    if (scratch_ids.dim() == 2) {
        TORCH_CHECK(scratch_ids.size(0) >= M && scratch_ids.size(1) >= total_slots,
                    "scratch_ids shape too small for [M, C + E]");
        scratch_i_stride = scratch_ids.size(1);
    } else {
        TORCH_CHECK(scratch_ids.numel() >= M * kMaxRescoreSlots,
                    "scratch_ids must have >= M * 32 elements");
    }

    const int64_t eff_valid_vocab =
        (valid_vocab_size > 0 && valid_vocab_size < V) ? valid_vocab_size : V;
    const float softcap_f = (softcap > 0.0) ? static_cast<float>(softcap) : 0.0f;
    const float inv_softcap_f = (softcap > 0.0) ? static_cast<float>(1.0 / softcap) : 0.0f;
    const bool cand_is_i32 = (cand_ids.scalar_type() == torch::kInt32);

    c10::cuda::CUDAGuard guard(hidden.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    float* s_scores_ptr = scratch_scores.data_ptr<float>();
    int64_t* s_ids_ptr = scratch_ids.data_ptr<int64_t>();
    const int32_t M_i32 = static_cast<int32_t>(M);
    const int32_t K_i32 = static_cast<int32_t>(K);
    const int32_t C_i32 = static_cast<int32_t>(C);
    const int32_t E_i32 = static_cast<int32_t>(E);

    if (weight.scalar_type() == torch::kBFloat16) {
        const auto* w_ptr = weight.data_ptr<at::BFloat16>();
        if (hidden.scalar_type() == torch::kBFloat16) {
            launch_two_level_rescore_stage1<at::BFloat16, at::BFloat16>(
                hidden.data_ptr<at::BFloat16>(), w_ptr, bias_ptr, bias_code,
                cand_ids.data_ptr(), cand_is_i32, extra_ptr, extra_is_i32,
                M_i32, K_i32, C_i32, E_i32, eff_valid_vocab, softcap_f, inv_softcap_f,
                s_scores_ptr, scratch_s_stride, s_ids_ptr, scratch_i_stride, stream);
        } else if (hidden.scalar_type() == torch::kFloat16) {
            launch_two_level_rescore_stage1<at::Half, at::BFloat16>(
                hidden.data_ptr<at::Half>(), w_ptr, bias_ptr, bias_code,
                cand_ids.data_ptr(), cand_is_i32, extra_ptr, extra_is_i32,
                M_i32, K_i32, C_i32, E_i32, eff_valid_vocab, softcap_f, inv_softcap_f,
                s_scores_ptr, scratch_s_stride, s_ids_ptr, scratch_i_stride, stream);
        } else if (hidden.scalar_type() == torch::kFloat32) {
            launch_two_level_rescore_stage1<float, at::BFloat16>(
                hidden.data_ptr<float>(), w_ptr, bias_ptr, bias_code,
                cand_ids.data_ptr(), cand_is_i32, extra_ptr, extra_is_i32,
                M_i32, K_i32, C_i32, E_i32, eff_valid_vocab, softcap_f, inv_softcap_f,
                s_scores_ptr, scratch_s_stride, s_ids_ptr, scratch_i_stride, stream);
        } else {
            TORCH_CHECK(false, "unsupported hidden dtype for mate_cuda_two_level_bf16_rescore");
        }
    } else {
        const auto* w_ptr = weight.data_ptr<at::Half>();
        if (hidden.scalar_type() == torch::kBFloat16) {
            launch_two_level_rescore_stage1<at::BFloat16, at::Half>(
                hidden.data_ptr<at::BFloat16>(), w_ptr, bias_ptr, bias_code,
                cand_ids.data_ptr(), cand_is_i32, extra_ptr, extra_is_i32,
                M_i32, K_i32, C_i32, E_i32, eff_valid_vocab, softcap_f, inv_softcap_f,
                s_scores_ptr, scratch_s_stride, s_ids_ptr, scratch_i_stride, stream);
        } else if (hidden.scalar_type() == torch::kFloat16) {
            launch_two_level_rescore_stage1<at::Half, at::Half>(
                hidden.data_ptr<at::Half>(), w_ptr, bias_ptr, bias_code,
                cand_ids.data_ptr(), cand_is_i32, extra_ptr, extra_is_i32,
                M_i32, K_i32, C_i32, E_i32, eff_valid_vocab, softcap_f, inv_softcap_f,
                s_scores_ptr, scratch_s_stride, s_ids_ptr, scratch_i_stride, stream);
        } else if (hidden.scalar_type() == torch::kFloat32) {
            launch_two_level_rescore_stage1<float, at::Half>(
                hidden.data_ptr<float>(), w_ptr, bias_ptr, bias_code,
                cand_ids.data_ptr(), cand_is_i32, extra_ptr, extra_is_i32,
                M_i32, K_i32, C_i32, E_i32, eff_valid_vocab, softcap_f, inv_softcap_f,
                s_scores_ptr, scratch_s_stride, s_ids_ptr, scratch_i_stride, stream);
        } else {
            TORCH_CHECK(false, "unsupported hidden dtype for mate_cuda_two_level_bf16_rescore");
        }
    }

    two_level_bf16_rescore_stage2_kernel<<<static_cast<unsigned int>(M), 32, 0, stream>>>(
        s_scores_ptr,
        scratch_s_stride,
        s_ids_ptr,
        scratch_i_stride,
        M_i32,
        static_cast<int32_t>(total_slots),
        out_argmax.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

template <typename T>
__device__ __forceinline__ void r4kv_compact_head_slots_typed(
    T* __restrict__ head_base,
    const int32_t* __restrict__ s_src_slots,
    const int32_t* __restrict__ s_dst_slots,
    int n_keep,
    int64_t stride_elem,
    int tid,
    int bdim) {
    for (int64_t elem = tid; elem < stride_elem; elem += bdim) {
        T tmp[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < n_keep) {
                tmp[j] = head_base[static_cast<int64_t>(s_src_slots[j]) * stride_elem + elem];
            }
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < n_keep) {
                head_base[static_cast<int64_t>(s_dst_slots[j]) * stride_elem + elem] = tmp[j];
            }
        }
    }
}

__device__ __forceinline__ void r4kv_compact_head_slots_dispatch(
    void* __restrict__ base_ptr,
    int64_t head_off_elem,
    const int32_t* __restrict__ s_src_slots,
    const int32_t* __restrict__ s_dst_slots,
    int n_keep,
    int64_t stride_elem,
    int elem_bytes,
    int tid,
    int bdim) {
    if (base_ptr == nullptr || stride_elem <= 0) {
        return;
    }
    if (elem_bytes == 1) {
        r4kv_compact_head_slots_typed<uint8_t>(
            reinterpret_cast<uint8_t*>(base_ptr) + head_off_elem,
            s_src_slots, s_dst_slots, n_keep, stride_elem, tid, bdim);
    } else if (elem_bytes == 2) {
        r4kv_compact_head_slots_typed<uint16_t>(
            reinterpret_cast<uint16_t*>(base_ptr) + head_off_elem,
            s_src_slots, s_dst_slots, n_keep, stride_elem, tid, bdim);
    } else if (elem_bytes == 4) {
        r4kv_compact_head_slots_typed<uint32_t>(
            reinterpret_cast<uint32_t*>(base_ptr) + head_off_elem,
            s_src_slots, s_dst_slots, n_keep, stride_elem, tid, bdim);
    }
}

__global__ void __launch_bounds__(128, 4) r4kv_compact_batched_kernel(
    const int64_t* __restrict__ kp_ptrs,
    const int64_t* __restrict__ vp_ptrs,
    const int64_t* __restrict__ ks_ptrs,
    const int64_t* __restrict__ vs_ptrs,
    const int32_t* __restrict__ path_idx,
    const int32_t* __restrict__ n_keep_dev,
    int num_layers,
    int n_kv_heads,
    int n_keep,
    int64_t start_pos,
    int64_t max_seq_len,
    int64_t kp_stride_elem,
    int64_t vp_stride_elem,
    int64_t ks_stride_elem,
    int kp_elem_bytes,
    int ks_elem_bytes) {
    const int cta = static_cast<int>(blockIdx.x);
    const int total_ctas = num_layers * n_kv_heads;
    int eff_n_keep = (n_keep_dev != nullptr) ? __ldg(n_keep_dev) : n_keep;
    if (eff_n_keep < 0) eff_n_keep = 0;
    if (eff_n_keep > 16) eff_n_keep = 16;
    if (n_keep_dev != nullptr && eff_n_keep > n_keep) eff_n_keep = n_keep;
    if (cta >= total_ctas || eff_n_keep <= 0 || max_seq_len <= 0) {
        return;
    }

    const int layer = cta / n_kv_heads;
    const int head = cta - layer * n_kv_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    __shared__ int32_t s_src_slots[16];
    __shared__ int32_t s_dst_slots[16];
    if (tid < eff_n_keep) {
        const int64_t src_pos = start_pos + static_cast<int64_t>(path_idx[tid]);
        const int64_t dst_pos = start_pos + static_cast<int64_t>(tid);
        int64_t s_mod = src_pos % max_seq_len;
        if (s_mod < 0) s_mod += max_seq_len;
        int64_t d_mod = dst_pos % max_seq_len;
        if (d_mod < 0) d_mod += max_seq_len;
        s_src_slots[tid] = static_cast<int32_t>(s_mod);
        s_dst_slots[tid] = static_cast<int32_t>(d_mod);
    }
    __syncthreads();

    void* kp_base = reinterpret_cast<void*>(static_cast<uintptr_t>(kp_ptrs[layer]));
    void* vp_base = reinterpret_cast<void*>(static_cast<uintptr_t>(vp_ptrs[layer]));
    void* ks_base = reinterpret_cast<void*>(static_cast<uintptr_t>(ks_ptrs[layer]));
    void* vs_base = reinterpret_cast<void*>(static_cast<uintptr_t>(vs_ptrs[layer]));

    const int64_t head_slot_base = static_cast<int64_t>(head) * max_seq_len;
    r4kv_compact_head_slots_dispatch(
        kp_base, head_slot_base * kp_stride_elem,
        s_src_slots, s_dst_slots, eff_n_keep, kp_stride_elem, kp_elem_bytes, tid, bdim);
    r4kv_compact_head_slots_dispatch(
        vp_base, head_slot_base * vp_stride_elem,
        s_src_slots, s_dst_slots, eff_n_keep, vp_stride_elem, kp_elem_bytes, tid, bdim);
    r4kv_compact_head_slots_dispatch(
        ks_base, head_slot_base * ks_stride_elem,
        s_src_slots, s_dst_slots, eff_n_keep, ks_stride_elem, ks_elem_bytes, tid, bdim);
    r4kv_compact_head_slots_dispatch(
        vs_base, head_slot_base * ks_stride_elem,
        s_src_slots, s_dst_slots, eff_n_keep, ks_stride_elem, ks_elem_bytes, tid, bdim);
}

}  // namespace

void mate_cuda_r4kv_compact_batched(
    torch::Tensor kp_ptrs,
    torch::Tensor vp_ptrs,
    torch::Tensor ks_ptrs,
    torch::Tensor vs_ptrs,
    torch::Tensor path_idx,
    int64_t start_pos,
    int64_t max_seq_len,
    int64_t n_kv_heads,
    int64_t kp_stride_elem,
    int64_t ks_stride_elem,
    int64_t kp_elem_bytes,
    int64_t ks_elem_bytes,
    int64_t vp_stride_elem,
    c10::optional<torch::Tensor> n_keep_dev) {
    TORCH_CHECK(kp_ptrs.is_cuda() && vp_ptrs.is_cuda() &&
                ks_ptrs.is_cuda() && vs_ptrs.is_cuda() && path_idx.is_cuda(),
                "mate_cuda_r4kv_compact_batched inputs must be CUDA tensors");
    TORCH_CHECK(kp_ptrs.is_contiguous() && vp_ptrs.is_contiguous() &&
                ks_ptrs.is_contiguous() && vs_ptrs.is_contiguous() && path_idx.is_contiguous(),
                "mate_cuda_r4kv_compact_batched inputs must be contiguous");
    TORCH_CHECK(kp_ptrs.scalar_type() == torch::kInt64 &&
                vp_ptrs.scalar_type() == torch::kInt64 &&
                ks_ptrs.scalar_type() == torch::kInt64 &&
                vs_ptrs.scalar_type() == torch::kInt64,
                "mate_cuda_r4kv_compact_batched pointer arrays must be int64");
    TORCH_CHECK(path_idx.scalar_type() == torch::kInt32,
                "mate_cuda_r4kv_compact_batched path_idx must be int32");

    const int32_t* n_keep_dev_ptr = nullptr;
    if (n_keep_dev.has_value() && n_keep_dev->defined() && n_keep_dev->numel() > 0) {
        const auto& nkd = *n_keep_dev;
        TORCH_CHECK(nkd.is_cuda() && nkd.is_contiguous() &&
                        nkd.scalar_type() == torch::kInt32 && nkd.numel() >= 1,
                    "mate_cuda_r4kv_compact_batched n_keep_dev must be contiguous CUDA int32[>= 1]");
        n_keep_dev_ptr = nkd.data_ptr<int32_t>();
    }

    const int64_t num_layers = kp_ptrs.numel();
    TORCH_CHECK(vp_ptrs.numel() == num_layers &&
                ks_ptrs.numel() == num_layers &&
                vs_ptrs.numel() == num_layers,
                "mate_cuda_r4kv_compact_batched pointer arrays must have equal length num_layers");
    const int64_t n_keep = path_idx.numel();
    if (n_keep_dev_ptr == nullptr) {
        TORCH_CHECK(n_keep >= 0 && n_keep <= 16,
                    "mate_cuda_r4kv_compact_batched requires 0 <= n_keep <= 16");
    }
    if (num_layers == 0 || n_kv_heads <= 0 || n_keep == 0) {
        return;
    }

    TORCH_CHECK(max_seq_len > 0, "mate_cuda_r4kv_compact_batched max_seq_len must be > 0");
    TORCH_CHECK(kp_elem_bytes == 1 || kp_elem_bytes == 2 || kp_elem_bytes == 4,
                "mate_cuda_r4kv_compact_batched kp_elem_bytes must be 1, 2, or 4");
    TORCH_CHECK(ks_elem_bytes == 2 || ks_elem_bytes == 4,
                "mate_cuda_r4kv_compact_batched ks_elem_bytes must be 2 or 4");

    const int max_keep = (n_keep > 16) ? 16 : static_cast<int>(n_keep);
    const int64_t eff_vp_stride = (vp_stride_elem >= 0) ? vp_stride_elem : kp_stride_elem;
    c10::cuda::CUDAGuard device_guard(kp_ptrs.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const unsigned int grid_x = static_cast<unsigned int>(num_layers * n_kv_heads);
    r4kv_compact_batched_kernel<<<grid_x, 128, 0, stream>>>(
        kp_ptrs.data_ptr<int64_t>(),
        vp_ptrs.data_ptr<int64_t>(),
        ks_ptrs.data_ptr<int64_t>(),
        vs_ptrs.data_ptr<int64_t>(),
        path_idx.data_ptr<int32_t>(),
        n_keep_dev_ptr,
        static_cast<int>(num_layers),
        static_cast<int>(n_kv_heads),
        max_keep,
        start_pos,
        max_seq_len,
        kp_stride_elem,
        eff_vp_stride,
        ks_stride_elem,
        static_cast<int>(kp_elem_bytes),
        static_cast<int>(ks_elem_bytes));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

__global__ void __launch_bounds__(256, 4) gather_layer_taps_kernel(
    const int64_t* __restrict__ tap_ptrs_i64,
    const int32_t* __restrict__ path_idx_i32,
    const int32_t* __restrict__ n_keep_dev,
    int32_t n_keep,
    int32_t n_taps,
    int64_t row_bytes,
    int64_t out_row_bytes,
    uint8_t* __restrict__ out_bytes) {
    const int32_t k = static_cast<int32_t>(blockIdx.x);
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    int32_t eff_n_keep = (n_keep_dev != nullptr) ? __ldg(n_keep_dev) : n_keep;
    if (eff_n_keep > n_keep) eff_n_keep = n_keep;
    if (eff_n_keep <= 0 || k >= eff_n_keep || t >= n_taps) return;

    const int32_t src_idx = __ldg(path_idx_i32 + k);
    if (src_idx < 0) return;

    const uint8_t* __restrict__ src_base =
        reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(__ldg(tap_ptrs_i64 + t)));
    const uint8_t* __restrict__ src_row = src_base + static_cast<int64_t>(src_idx) * row_bytes;
    uint8_t* __restrict__ dst_row =
        out_bytes + static_cast<int64_t>(k) * out_row_bytes + static_cast<int64_t>(t) * row_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src_row);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst_row);

    if (((src_addr | dst_addr) & 15u) == 0u) {
        const int64_t n_vec = row_bytes >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src_row);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst_row);
        for (int64_t i = tid; i < n_vec; i += 256) {
            d4[i] = __ldg(s4 + i);
        }
        const int64_t tail_off = n_vec << 4;
        for (int64_t b = tail_off + tid; b < row_bytes; b += 256) {
            dst_row[b] = src_row[b];
        }
    } else if (((src_addr | dst_addr) & 3u) == 0u) {
        const int64_t n_u32 = row_bytes >> 2;
        const uint32_t* __restrict__ s1 = reinterpret_cast<const uint32_t*>(src_row);
        uint32_t* __restrict__ d1 = reinterpret_cast<uint32_t*>(dst_row);
        for (int64_t i = tid; i < n_u32; i += 256) {
            d1[i] = __ldg(s1 + i);
        }
        const int64_t tail_off = n_u32 << 2;
        for (int64_t b = tail_off + tid; b < row_bytes; b += 256) {
            dst_row[b] = src_row[b];
        }
    } else {
        for (int64_t b = tid; b < row_bytes; b += 256) {
            dst_row[b] = src_row[b];
        }
    }
}

}  // namespace

void mate_cuda_gather_layer_taps(
    torch::Tensor tap_ptrs_i64,
    torch::Tensor path_idx_i32,
    int64_t n_keep,
    int64_t n_taps,
    int64_t hidden_dim,
    torch::Tensor out_ctx_buf,
    c10::optional<torch::Tensor> n_keep_dev) {
    TORCH_CHECK(tap_ptrs_i64.is_cuda() && path_idx_i32.is_cuda() && out_ctx_buf.is_cuda(),
                "mate_cuda_gather_layer_taps inputs must be CUDA tensors");
    TORCH_CHECK(tap_ptrs_i64.is_contiguous() && path_idx_i32.is_contiguous() &&
                    out_ctx_buf.is_contiguous(),
                "mate_cuda_gather_layer_taps inputs must be contiguous");
    TORCH_CHECK(tap_ptrs_i64.scalar_type() == torch::kInt64,
                "mate_cuda_gather_layer_taps tap_ptrs_i64 must be int64");
    TORCH_CHECK(path_idx_i32.scalar_type() == torch::kInt32,
                "mate_cuda_gather_layer_taps path_idx_i32 must be int32");
    TORCH_CHECK(out_ctx_buf.scalar_type() == torch::kBFloat16 ||
                    out_ctx_buf.scalar_type() == torch::kFloat16 ||
                    out_ctx_buf.scalar_type() == torch::kFloat32,
                "mate_cuda_gather_layer_taps out_ctx_buf must be bfloat16, float16, or float32");
    TORCH_CHECK(n_keep >= 0 && n_taps >= 0 && hidden_dim >= 0,
                "mate_cuda_gather_layer_taps requires non-negative sizes");

    const int32_t* n_keep_dev_ptr = nullptr;
    if (n_keep_dev.has_value() && n_keep_dev->defined() && n_keep_dev->numel() > 0) {
        const auto& nkd = *n_keep_dev;
        TORCH_CHECK(nkd.is_cuda() && nkd.is_contiguous() &&
                        nkd.scalar_type() == torch::kInt32 && nkd.numel() >= 1,
                    "mate_cuda_gather_layer_taps n_keep_dev must be contiguous CUDA int32[>= 1]");
        n_keep_dev_ptr = nkd.data_ptr<int32_t>();
    }

    if (n_keep == 0 || n_taps == 0 || hidden_dim == 0) {
        return;
    }

    TORCH_CHECK(tap_ptrs_i64.numel() >= n_taps,
                "mate_cuda_gather_layer_taps tap_ptrs_i64 too small");
    TORCH_CHECK(path_idx_i32.numel() >= n_keep,
                "mate_cuda_gather_layer_taps path_idx_i32 too small");
    TORCH_CHECK(out_ctx_buf.dim() == 2 || (out_ctx_buf.dim() == 3 && out_ctx_buf.size(0) == 1),
                "mate_cuda_gather_layer_taps out_ctx_buf must be [cap, D] or [1, cap, D]");

    const int64_t cap_k = (out_ctx_buf.dim() == 3) ? out_ctx_buf.size(1) : out_ctx_buf.size(0);
    const int64_t out_dim = (out_ctx_buf.dim() == 3) ? out_ctx_buf.size(2) : out_ctx_buf.size(1);
    const int64_t out_k_stride =
        (out_ctx_buf.dim() == 3) ? out_ctx_buf.stride(1) : out_ctx_buf.stride(0);
    TORCH_CHECK(cap_k >= n_keep && out_dim >= n_taps * hidden_dim,
                "mate_cuda_gather_layer_taps out_ctx_buf too small for n_keep x (n_taps * hidden_dim)");

    const int64_t elem_bytes = (out_ctx_buf.scalar_type() == torch::kFloat32) ? 4 : 2;
    const int64_t row_bytes = hidden_dim * elem_bytes;
    const int64_t out_row_bytes = out_k_stride * elem_bytes;

    c10::cuda::CUDAGuard device_guard(out_ctx_buf.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid(static_cast<unsigned int>(n_keep), static_cast<unsigned int>(n_taps));
    gather_layer_taps_kernel<<<grid, 256, 0, stream>>>(
        tap_ptrs_i64.data_ptr<int64_t>(),
        path_idx_i32.data_ptr<int32_t>(),
        n_keep_dev_ptr,
        static_cast<int32_t>(n_keep),
        static_cast<int32_t>(n_taps),
        row_bytes,
        out_row_bytes,
        reinterpret_cast<uint8_t*>(out_ctx_buf.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

__device__ __forceinline__ float dot_u32_nibbles_f32(
    uint32_t w,
    float xl0,
    float xl1,
    float xl2,
    float xl3,
    float xh0,
    float xh1,
    float xh2,
    float xh3) {
    float s = 0.0f;
    s = fmaf(static_cast<float>(static_cast<int32_t>(w & 0xFU) - 8), xl0, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>((w >> 8) & 0xFU) - 8), xl1, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>((w >> 16) & 0xFU) - 8), xl2, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>((w >> 24) & 0xFU) - 8), xl3, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>((w >> 4) & 0xFU) - 8), xh0, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>((w >> 12) & 0xFU) - 8), xh1, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>((w >> 20) & 0xFU) - 8), xh2, s);
    s = fmaf(static_cast<float>(static_cast<int32_t>((w >> 28) & 0xFU) - 8), xh3, s);
    return s;
}

__device__ __forceinline__ uint4 load_qweight_blk32(const uint8_t* row_bytes, int32_t blk, bool aligned16) {
    if (aligned16) {
        return __ldg(reinterpret_cast<const uint4*>(row_bytes) + blk);
    }
    const uint8_t* p = row_bytes + (static_cast<int64_t>(blk) << 4);
    uint4 out;
    out.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
            (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    out.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
            (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
    out.z = static_cast<uint32_t>(p[8]) | (static_cast<uint32_t>(p[9]) << 8) |
            (static_cast<uint32_t>(p[10]) << 16) | (static_cast<uint32_t>(p[11]) << 24);
    out.w = static_cast<uint32_t>(p[12]) | (static_cast<uint32_t>(p[13]) << 8) |
            (static_cast<uint32_t>(p[14]) << 16) | (static_cast<uint32_t>(p[15]) << 24);
    return out;
}

// Stage 1: Exact full-K W4A16 half-split INT4 dot product per candidate (m, s).
template <typename XType>
__global__ void __launch_bounds__(128) int4_rescore_stage1_kernel(
    const XType* __restrict__ x,
    int64_t x_row_stride,
    const uint8_t* __restrict__ qweight,
    const void* __restrict__ qscale,
    int qscale_dtype_code,
    const void* __restrict__ bias,
    int bias_dtype_code,
    const void* __restrict__ cand_ids,
    bool cand_is_i32,
    int32_t M,
    int32_t K,
    int32_t K_pad,
    int32_t group_shift,
    int32_t num_groups,
    int32_t C,
    int64_t eff_valid_vocab,
    float softcap,
    float inv_softcap,
    float* __restrict__ scratch_scores,
    int64_t scratch_s_stride,
    int64_t* __restrict__ scratch_ids,
    int64_t scratch_i_stride) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (m >= M || s >= C) return;

    const int64_t id = load_id_i64(cand_ids, static_cast<int64_t>(m) * C + s, cand_is_i32);
    if (id < 0 || id >= eff_valid_vocab) {
        if (threadIdx.x == 0) {
            scratch_scores[static_cast<int64_t>(m) * scratch_s_stride + s] = -FLT_MAX;
            scratch_ids[static_cast<int64_t>(m) * scratch_i_stride + s] = INT64_MAX;
        }
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const XType* x_row = x + static_cast<int64_t>(m) * x_row_stride;
    const uint8_t* w_row_bytes = qweight + id * static_cast<int64_t>(K_pad >> 1);
    const bool w_aligned16 = (reinterpret_cast<uintptr_t>(w_row_bytes) & 15U) == 0U;
    const bool x_vec4_ok = is_vec4_aligned<XType>(x_row);
    const int32_t num_blk32 = K_pad >> 5;
    const int64_t sc_row_base = id * static_cast<int64_t>(num_groups);

    float acc = 0.0f;
    for (int32_t blk = tid; blk < num_blk32; blk += 128) {
        const uint4 w4 = load_qweight_blk32(w_row_bytes, blk, w_aligned16);
        const int32_t k_base = blk << 5;
        const int32_t grp = k_base >> group_shift;
        const float sc = load_typed_f32(qscale, sc_row_base + grp, qscale_dtype_code);

        float blk_dot = 0.0f;
        if (x_vec4_ok && (k_base + 31 < K)) {
            float lo0[4], lo1[4], lo2[4], lo3[4];
            float hi0[4], hi1[4], hi2[4], hi3[4];
            load_vec4_f32<XType>(x_row, k_base + 0, lo0);
            load_vec4_f32<XType>(x_row, k_base + 4, lo1);
            load_vec4_f32<XType>(x_row, k_base + 8, lo2);
            load_vec4_f32<XType>(x_row, k_base + 12, lo3);
            load_vec4_f32<XType>(x_row, k_base + 16, hi0);
            load_vec4_f32<XType>(x_row, k_base + 20, hi1);
            load_vec4_f32<XType>(x_row, k_base + 24, hi2);
            load_vec4_f32<XType>(x_row, k_base + 28, hi3);
            blk_dot += dot_u32_nibbles_f32(
                w4.x, lo0[0], lo0[1], lo0[2], lo0[3], hi0[0], hi0[1], hi0[2], hi0[3]);
            blk_dot += dot_u32_nibbles_f32(
                w4.y, lo1[0], lo1[1], lo1[2], lo1[3], hi1[0], hi1[1], hi1[2], hi1[3]);
            blk_dot += dot_u32_nibbles_f32(
                w4.z, lo2[0], lo2[1], lo2[2], lo2[3], hi2[0], hi2[1], hi2[2], hi2[3]);
            blk_dot += dot_u32_nibbles_f32(
                w4.w, lo3[0], lo3[1], lo3[2], lo3[3], hi3[0], hi3[1], hi3[2], hi3[3]);
        } else {
            const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int32_t base_lo = k_base + (p << 2);
                const int32_t base_hi = k_base + 16 + (p << 2);
                const float xl0 = (base_lo + 0 < K) ? load_as_f32<XType>(x_row, base_lo + 0) : 0.0f;
                const float xl1 = (base_lo + 1 < K) ? load_as_f32<XType>(x_row, base_lo + 1) : 0.0f;
                const float xl2 = (base_lo + 2 < K) ? load_as_f32<XType>(x_row, base_lo + 2) : 0.0f;
                const float xl3 = (base_lo + 3 < K) ? load_as_f32<XType>(x_row, base_lo + 3) : 0.0f;
                const float xh0 = (base_hi + 0 < K) ? load_as_f32<XType>(x_row, base_hi + 0) : 0.0f;
                const float xh1 = (base_hi + 1 < K) ? load_as_f32<XType>(x_row, base_hi + 1) : 0.0f;
                const float xh2 = (base_hi + 2 < K) ? load_as_f32<XType>(x_row, base_hi + 2) : 0.0f;
                const float xh3 = (base_hi + 3 < K) ? load_as_f32<XType>(x_row, base_hi + 3) : 0.0f;
                blk_dot += dot_u32_nibbles_f32(words[p], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);
            }
        }
        acc = fmaf(blk_dot, sc, acc);
    }

    acc = warp_sum(acc);

    __shared__ float s_warp[4];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();

    if (wid == 0) {
        float sum = (lane < 4) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
        }
        if (lane == 0) {
            if (bias != nullptr) {
                sum += load_typed_f32(bias, id, bias_dtype_code);
            }
            sum = apply_optional_softcap(sum, softcap, inv_softcap);
            scratch_scores[static_cast<int64_t>(m) * scratch_s_stride + s] = sanitize_f32(sum);
            scratch_ids[static_cast<int64_t>(m) * scratch_i_stride + s] = id;
        }
    }
}

// Stage 2: Exact sorted deduplicated Top-K (k <= 16) over C <= 256 rescored candidates.
__global__ void __launch_bounds__(256) int4_rescore_topk_stage2_kernel(
    const float* __restrict__ scratch_scores,
    int64_t scratch_s_stride,
    const int64_t* __restrict__ scratch_ids,
    int64_t scratch_i_stride,
    int32_t M,
    int32_t C,
    int32_t top_k,
    float* __restrict__ out_vals,
    void* __restrict__ out_idx,
    bool out_is_i32) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;

    float my_v = -FLT_MAX;
    int64_t my_id = INT64_MAX;
    if (tid < C) {
        my_v = scratch_scores[static_cast<int64_t>(m) * scratch_s_stride + tid];
        my_id = scratch_ids[static_cast<int64_t>(m) * scratch_i_stride + tid];
    }

    __shared__ float s_v[8];
    __shared__ int64_t s_id[8];
    __shared__ int s_tid[8];
    __shared__ int64_t s_win_id;
    __shared__ int s_win_tid;

    for (int32_t k_it = 0; k_it < top_k; ++k_it) {
        float cv = my_v;
        int64_t ci = my_id;
        int ctid = tid;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, cv, off);
            const int64_t oi = __shfl_down_sync(0xFFFFFFFFu, ci, off);
            const int ot = __shfl_down_sync(0xFFFFFFFFu, ctid, off);
            if (ov > cv || (ov == cv && oi < ci)) {
                cv = ov;
                ci = oi;
                ctid = ot;
            }
        }
        if (lane == 0) {
            s_v[wid] = cv;
            s_id[wid] = ci;
            s_tid[wid] = ctid;
        }
        __syncthreads();

        if (wid == 0) {
            float wv = (lane < 8) ? s_v[lane] : -FLT_MAX;
            int64_t wi = (lane < 8) ? s_id[lane] : INT64_MAX;
            int wtid = (lane < 8) ? s_tid[lane] : 256;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int64_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                const int ot = __shfl_down_sync(0xFFFFFFFFu, wtid, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                    wtid = ot;
                }
            }
            if (lane == 0) {
                const int64_t out_pos = static_cast<int64_t>(m) * top_k + k_it;
                out_vals[out_pos] = wv;
                store_id_out(out_idx, out_pos, (wi < INT64_MAX && wi >= 0) ? wi : 0, out_is_i32);
                s_win_id = wi;
                s_win_tid = wtid;
            }
        }
        __syncthreads();

        if (tid == s_win_tid || (s_win_id < INT64_MAX && my_id == s_win_id)) {
            my_v = -FLT_MAX;
            my_id = INT64_MAX;
        }
    }
}

template <typename XType>
void launch_int4_rescore_stage1(
    const XType* x_ptr,
    int64_t x_row_stride,
    const uint8_t* qweight_ptr,
    const void* qscale_ptr,
    int qscale_code,
    const void* bias_ptr,
    int bias_code,
    const void* cand_ptr,
    bool cand_is_i32,
    int32_t M,
    int32_t K,
    int32_t K_pad,
    int32_t group_shift,
    int32_t num_groups,
    int32_t C,
    int64_t eff_valid_vocab,
    float softcap_f,
    float inv_softcap_f,
    float* scratch_scores_ptr,
    int64_t scratch_s_stride,
    int64_t* scratch_ids_ptr,
    int64_t scratch_i_stride,
    cudaStream_t stream) {
    dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(C));
    int4_rescore_stage1_kernel<XType><<<grid, 128, 0, stream>>>(
        x_ptr, x_row_stride, qweight_ptr, qscale_ptr, qscale_code,
        bias_ptr, bias_code, cand_ptr, cand_is_i32,
        M, K, K_pad, group_shift, num_groups, C, eff_valid_vocab,
        softcap_f, inv_softcap_f,
        scratch_scores_ptr, scratch_s_stride, scratch_ids_ptr, scratch_i_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ uint32_t f2_to_fp16x2_u32(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__device__ __forceinline__ void store_vec4_f32(T* ptr, int64_t base_idx, const float vals[4]);

template <>
__device__ __forceinline__ void store_vec4_f32<float>(
    float* ptr, int64_t base_idx, const float vals[4]) {
    *reinterpret_cast<float4*>(ptr + base_idx) =
        make_float4(vals[0], vals[1], vals[2], vals[3]);
}

template <>
__device__ __forceinline__ void store_vec4_f32<at::BFloat16>(
    at::BFloat16* ptr, int64_t base_idx, const float vals[4]) {
    uint2 u;
    u.x = f2_to_bf16x2_u32(vals[0], vals[1]);
    u.y = f2_to_bf16x2_u32(vals[2], vals[3]);
    *reinterpret_cast<uint2*>(ptr + base_idx) = u;
}

template <>
__device__ __forceinline__ void store_vec4_f32<at::Half>(
    at::Half* ptr, int64_t base_idx, const float vals[4]) {
    uint2 u;
    u.x = f2_to_fp16x2_u32(vals[0], vals[1]);
    u.y = f2_to_fp16x2_u32(vals[2], vals[3]);
    *reinterpret_cast<uint2*>(ptr + base_idx) = u;
}

template <typename T>
__device__ __forceinline__ void store_vec8_f32(T* ptr, int64_t base_idx, const float vals[8]);

template <>
__device__ __forceinline__ void store_vec8_f32<float>(
    float* ptr, int64_t base_idx, const float vals[8]) {
    *reinterpret_cast<float4*>(ptr + base_idx) =
        make_float4(vals[0], vals[1], vals[2], vals[3]);
    *reinterpret_cast<float4*>(ptr + base_idx + 4) =
        make_float4(vals[4], vals[5], vals[6], vals[7]);
}

template <>
__device__ __forceinline__ void store_vec8_f32<at::BFloat16>(
    at::BFloat16* ptr, int64_t base_idx, const float vals[8]) {
    uint4 u;
    u.x = f2_to_bf16x2_u32(vals[0], vals[1]);
    u.y = f2_to_bf16x2_u32(vals[2], vals[3]);
    u.z = f2_to_bf16x2_u32(vals[4], vals[5]);
    u.w = f2_to_bf16x2_u32(vals[6], vals[7]);
    *reinterpret_cast<uint4*>(ptr + base_idx) = u;
}

template <>
__device__ __forceinline__ void store_vec8_f32<at::Half>(
    at::Half* ptr, int64_t base_idx, const float vals[8]) {
    uint4 u;
    u.x = f2_to_fp16x2_u32(vals[0], vals[1]);
    u.y = f2_to_fp16x2_u32(vals[2], vals[3]);
    u.z = f2_to_fp16x2_u32(vals[4], vals[5]);
    u.w = f2_to_fp16x2_u32(vals[6], vals[7]);
    *reinterpret_cast<uint4*>(ptr + base_idx) = u;
}

// Single-pass warp-per-row RMSNorm for D <= 256 (head_dim=64/128/256, QK-norm, etc.).
template <typename XType>
__global__ void __launch_bounds__(128) rmsnorm_warp_kernel(
    const XType* __restrict__ x,
    const void* __restrict__ weight,
    int w_dtype_code,
    int64_t rows,
    int32_t D,
    float inv_D,
    float eps,
    float weight_offset,
    XType* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + wid;
    if (row >= rows) return;

    const XType* x_row = x + row * static_cast<int64_t>(D);
    XType* out_row = out + row * static_cast<int64_t>(D);

    if (D == 128 && is_vec4_aligned<XType>(x_row) && is_vec4_aligned<XType>(out_row)) {
        const int64_t base = static_cast<int64_t>(lane) << 2;
        float xv[4];
        load_vec4_f32<XType>(x_row, base, xv);
        float sq = fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], xv[3] * xv[3])));
        sq = warp_sum(sq);
        const float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(sq * inv_D + eps), 0);
        float yv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = load_typed_f32(weight, base + j, w_dtype_code) + weight_offset;
            yv[j] = xv[j] * inv_rms * w;
        }
        store_vec4_f32<XType>(out_row, base, yv);
        return;
    }

    float reg[8];
    int n_reg = 0;
    float sq = 0.0f;
    for (int32_t k = lane; k < D; k += 32) {
        const float v = load_as_f32<XType>(x_row, k);
        reg[n_reg++] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    const float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(sq * inv_D + eps), 0);

    int idx_r = 0;
    for (int32_t k = lane; k < D; k += 32) {
        const float w = load_typed_f32(weight, k, w_dtype_code) + weight_offset;
        store_and_round_f32<XType>(out_row, k, reg[idx_r++] * inv_rms * w);
    }
}

// Vectorized block-per-row RMSNorm for D > 256 (hidden_size=2048/4096/5120/7168/8192, etc.).
template <typename XType>
__global__ void __launch_bounds__(256) rmsnorm_block_kernel(
    const XType* __restrict__ x,
    const void* __restrict__ weight,
    int w_dtype_code,
    int64_t rows,
    int32_t D,
    float inv_D,
    float eps,
    float weight_offset,
    XType* __restrict__ out) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const XType* x_row = x + row * static_cast<int64_t>(D);
    XType* out_row = out + row * static_cast<int64_t>(D);

    const bool vec8_ok = ((D & 7) == 0) && is_vec8_aligned<XType>(x_row) &&
                         is_vec8_aligned<XType>(out_row);

    float sq = 0.0f;
    if (vec8_ok) {
        const int32_t d_vec = D >> 3;
        for (int32_t kv = tid; kv < d_vec; kv += 256) {
            float xv[8];
            load_vec8_f32<XType>(x_row, static_cast<int64_t>(kv) << 3, xv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sq = fmaf(xv[j], xv[j], sq);
            }
        }
    } else {
        for (int32_t k = tid; k < D; k += 256) {
            const float v = load_as_f32<XType>(x_row, k);
            sq = fmaf(v, v, sq);
        }
    }

    sq = warp_sum(sq);
    __shared__ float s_warp[8];
    __shared__ float s_inv_rms;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_warp[wid] = sq;
    }
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            s_inv_rms = rsqrtf(tot * inv_D + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    if (vec8_ok) {
        const int32_t d_vec = D >> 3;
        for (int32_t kv = tid; kv < d_vec; kv += 256) {
            const int64_t base = static_cast<int64_t>(kv) << 3;
            float xv[8];
            float yv[8];
            load_vec8_f32<XType>(x_row, base, xv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = load_typed_f32(weight, base + j, w_dtype_code) + weight_offset;
                yv[j] = xv[j] * inv_rms * w;
            }
            store_vec8_f32<XType>(out_row, base, yv);
        }
    } else {
        for (int32_t k = tid; k < D; k += 256) {
            const float v = load_as_f32<XType>(x_row, k);
            const float w = load_typed_f32(weight, k, w_dtype_code) + weight_offset;
            store_and_round_f32<XType>(out_row, k, v * inv_rms * w);
        }
    }
}

template <typename XType>
void launch_rmsnorm_typed(
    const XType* x_ptr,
    const void* w_ptr,
    int w_code,
    int64_t rows,
    int32_t D,
    float inv_D,
    float eps_f,
    float w_offset_f,
    XType* out_ptr,
    cudaStream_t stream) {
    if (D <= 256) {
        const unsigned int blocks = static_cast<unsigned int>((rows + 3) / 4);
        rmsnorm_warp_kernel<XType><<<blocks, 128, 0, stream>>>(
            x_ptr, w_ptr, w_code, rows, D, inv_D, eps_f, w_offset_f, out_ptr);
    } else {
        rmsnorm_block_kernel<XType><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            x_ptr, w_ptr, w_code, rows, D, inv_D, eps_f, w_offset_f, out_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Single-warp (<<<1, 32>>>) exact speculative tree acceptance walk (m_tok <= 32).
__global__ void __launch_bounds__(32) tree_accept_kernel(
    const void* __restrict__ tree_tokens,
    bool tok_is_i32,
    const void* __restrict__ tree_parent,
    bool par_is_i32,
    const void* __restrict__ verify_argmax,
    bool argm_is_i32,
    int32_t m_tok,
    int32_t* __restrict__ out_acc_path_i32,
    int64_t* __restrict__ out_emitted_i64,
    int64_t* __restrict__ out_meta_i64,
    int64_t* __restrict__ out_packed_i64,
    int32_t* __restrict__ out_n_keep_i32) {
    const int lane = static_cast<int>(threadIdx.x);
    const bool in_range = (lane < m_tok);

    const int64_t my_tok = in_range ? load_id_i64(tree_tokens, lane, tok_is_i32) : 0;
    const int32_t my_par = in_range ? static_cast<int32_t>(load_id_i64(tree_parent, lane, par_is_i32)) : -1;
    const int64_t my_argm = in_range ? load_id_i64(verify_argmax, lane, argm_is_i32) : 0;
    const bool valid_child = (lane >= 1) && in_range && (my_par >= 0) && (my_par < lane);

    if (lane == 0) {
        out_acc_path_i32[0] = 0;
        if (out_packed_i64 != nullptr) {
            out_packed_i64[3 + m_tok] = 0;
        }
    }

    int cur_node = 0;
    int step = 0;
    int64_t last_emitted = 0;

    for (int iter = 0; iter < m_tok; ++iter) {
        const int64_t pred_tok = __shfl_sync(0xFFFFFFFFu, my_argm, cur_node);
        const bool is_match = valid_child && (my_par == cur_node) && (my_tok == pred_tok);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_match);
        const int matched_child = (mask != 0U) ? (__ffs(static_cast<int>(mask)) - 1) : -1;

        if (lane == 0) {
            out_emitted_i64[step] = pred_tok;
            if (out_packed_i64 != nullptr) {
                out_packed_i64[3 + step] = pred_tok;
            }
        }
        last_emitted = pred_tok;
        step += 1;

        if (matched_child >= 0) {
            if (lane == 0) {
                out_acc_path_i32[step] = matched_child;
                if (out_packed_i64 != nullptr) {
                    out_packed_i64[3 + m_tok + step] = static_cast<int64_t>(matched_child);
                }
            }
            cur_node = matched_child;
        } else {
            break;
        }
    }

    const int n_keep = step;
    if (in_range && lane >= n_keep) {
        out_acc_path_i32[lane] = -1;
        out_emitted_i64[lane] = -1;
        if (out_packed_i64 != nullptr) {
            out_packed_i64[3 + lane] = -1;
            out_packed_i64[3 + m_tok + lane] = -1;
        }
    }
    if (lane == 0) {
        out_meta_i64[0] = static_cast<int64_t>(n_keep);
        out_meta_i64[1] = static_cast<int64_t>(n_keep - 1);
        out_meta_i64[2] = last_emitted;
        if (out_packed_i64 != nullptr) {
            out_packed_i64[0] = static_cast<int64_t>(n_keep);
            out_packed_i64[1] = static_cast<int64_t>(n_keep - 1);
            out_packed_i64[2] = last_emitted;
        }
        if (out_n_keep_i32 != nullptr) {
            out_n_keep_i32[0] = static_cast<int32_t>(n_keep);
        }
    }
}

}  // namespace

void mate_cuda_int4_rescore_topk(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor qscale,
    int64_t group_size,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor cand_ids,
    int64_t valid_vocab_size,
    double softcap,
    int64_t top_k,
    torch::Tensor scratch_scores,
    torch::Tensor scratch_ids,
    torch::Tensor out_vals,
    torch::Tensor out_idx) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && qscale.is_cuda() && cand_ids.is_cuda() &&
                    scratch_scores.is_cuda() && scratch_ids.is_cuda() &&
                    out_vals.is_cuda() && out_idx.is_cuda(),
                "all tensors in mate_cuda_int4_rescore_topk must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1,
                "x must be 2D [M, K] with contiguous inner dim");
    TORCH_CHECK(qweight.dim() == 2 && qweight.scalar_type() == torch::kUInt8 && qweight.is_contiguous(),
                "qweight must be contiguous uint8 [N, K_pad / 2]");
    TORCH_CHECK(qscale.dim() == 2 && qscale.is_contiguous(),
                "qscale must be contiguous 2D [N, K_pad / group_size]");
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                "group_size must be 32, 64, or 128");
    TORCH_CHECK(cand_ids.dim() == 2 && cand_ids.is_contiguous() &&
                    (cand_ids.scalar_type() == torch::kInt64 || cand_ids.scalar_type() == torch::kInt32),
                "cand_ids must be contiguous 2D [M, C] int64 or int32");
    TORCH_CHECK(scratch_scores.is_contiguous() && scratch_scores.scalar_type() == torch::kFloat32,
                "scratch_scores must be contiguous float32");
    TORCH_CHECK(scratch_ids.is_contiguous() && scratch_ids.scalar_type() == torch::kInt64,
                "scratch_ids must be contiguous int64");
    TORCH_CHECK(out_vals.is_contiguous() && out_vals.scalar_type() == torch::kFloat32,
                "out_vals must be contiguous float32");
    TORCH_CHECK(out_idx.is_contiguous() &&
                    (out_idx.scalar_type() == torch::kInt64 || out_idx.scalar_type() == torch::kInt32),
                "out_idx must be contiguous int64 or int32");

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = qweight.size(0);
    const int64_t K_pad = qweight.size(1) * 2;
    const int64_t num_groups = K_pad / group_size;
    const int64_t C = cand_ids.size(1);

    TORCH_CHECK(M >= 0 && M <= 16 && N > 0 && K > 0 && K_pad >= K,
                "invalid dimensions for mate_cuda_int4_rescore_topk (require M <= 16)");
    TORCH_CHECK((K_pad % 32) == 0 && (K_pad % group_size) == 0,
                "K_pad must be divisible by 32 and group_size");
    TORCH_CHECK(qscale.size(0) == N && qscale.size(1) == num_groups,
                "qscale shape mismatch against [N, K_pad / group_size]");
    TORCH_CHECK(cand_ids.size(0) == M && C >= 1 && C <= 256,
                "cand_ids must have shape [M, C] with 1 <= C <= 256");
    TORCH_CHECK(top_k >= 1 && top_k <= 16,
                "top_k must be in [1, 16] for mate_cuda_int4_rescore_topk");

    if (M == 0) return;

    const int64_t scratch_s_stride = (scratch_scores.dim() == 2) ? scratch_scores.size(1) : C;
    const int64_t scratch_i_stride = (scratch_ids.dim() == 2) ? scratch_ids.size(1) : C;
    TORCH_CHECK(scratch_s_stride >= C && scratch_scores.numel() >= M * scratch_s_stride,
                "scratch_scores buffer too small");
    TORCH_CHECK(scratch_i_stride >= C && scratch_ids.numel() >= M * scratch_i_stride,
                "scratch_ids buffer too small");
    TORCH_CHECK(out_vals.numel() >= M * top_k && out_idx.numel() >= M * top_k,
                "out_vals / out_idx buffers too small");

    const int qscale_code = tensor_dtype_code(qscale, "qscale");
    const void* bias_ptr = nullptr;
    int bias_code = 0;
    if (bias_opt.has_value() && bias_opt->defined() && bias_opt->numel() > 0) {
        const auto& b = *bias_opt;
        TORCH_CHECK(b.is_cuda() && b.is_contiguous() && b.numel() >= N,
                    "bias must be contiguous CUDA tensor of size >= N");
        bias_code = tensor_dtype_code(b, "bias");
        bias_ptr = b.data_ptr();
    }

    const int64_t eff_valid =
        (valid_vocab_size > 0 && valid_vocab_size < N) ? valid_vocab_size : N;
    const float softcap_f = (softcap > 0.0) ? static_cast<float>(softcap) : 0.0f;
    const float inv_softcap_f = (softcap > 0.0) ? static_cast<float>(1.0 / softcap) : 0.0f;
    const int32_t group_shift = (group_size == 32) ? 5 : ((group_size == 64) ? 6 : 7);
    const bool cand_is_i32 = (cand_ids.scalar_type() == torch::kInt32);
    const bool out_is_i32 = (out_idx.scalar_type() == torch::kInt32);

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x.scalar_type() == torch::kBFloat16) {
        launch_int4_rescore_stage1<at::BFloat16>(
            x.data_ptr<at::BFloat16>(), x.stride(0),
            qweight.data_ptr<uint8_t>(), qscale.data_ptr(), qscale_code,
            bias_ptr, bias_code, cand_ids.data_ptr(), cand_is_i32,
            static_cast<int32_t>(M), static_cast<int32_t>(K), static_cast<int32_t>(K_pad),
            group_shift, static_cast<int32_t>(num_groups), static_cast<int32_t>(C),
            eff_valid, softcap_f, inv_softcap_f,
            scratch_scores.data_ptr<float>(), scratch_s_stride,
            scratch_ids.data_ptr<int64_t>(), scratch_i_stride, stream);
    } else if (x.scalar_type() == torch::kFloat16) {
        launch_int4_rescore_stage1<at::Half>(
            x.data_ptr<at::Half>(), x.stride(0),
            qweight.data_ptr<uint8_t>(), qscale.data_ptr(), qscale_code,
            bias_ptr, bias_code, cand_ids.data_ptr(), cand_is_i32,
            static_cast<int32_t>(M), static_cast<int32_t>(K), static_cast<int32_t>(K_pad),
            group_shift, static_cast<int32_t>(num_groups), static_cast<int32_t>(C),
            eff_valid, softcap_f, inv_softcap_f,
            scratch_scores.data_ptr<float>(), scratch_s_stride,
            scratch_ids.data_ptr<int64_t>(), scratch_i_stride, stream);
    } else if (x.scalar_type() == torch::kFloat32) {
        launch_int4_rescore_stage1<float>(
            x.data_ptr<float>(), x.stride(0),
            qweight.data_ptr<uint8_t>(), qscale.data_ptr(), qscale_code,
            bias_ptr, bias_code, cand_ids.data_ptr(), cand_is_i32,
            static_cast<int32_t>(M), static_cast<int32_t>(K), static_cast<int32_t>(K_pad),
            group_shift, static_cast<int32_t>(num_groups), static_cast<int32_t>(C),
            eff_valid, softcap_f, inv_softcap_f,
            scratch_scores.data_ptr<float>(), scratch_s_stride,
            scratch_ids.data_ptr<int64_t>(), scratch_i_stride, stream);
    } else {
        TORCH_CHECK(false, "unsupported x dtype for mate_cuda_int4_rescore_topk");
    }

    int4_rescore_topk_stage2_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        scratch_scores.data_ptr<float>(),
        scratch_s_stride,
        scratch_ids.data_ptr<int64_t>(),
        scratch_i_stride,
        static_cast<int32_t>(M),
        static_cast<int32_t>(C),
        static_cast<int32_t>(top_k),
        out_vals.data_ptr<float>(),
        out_idx.data_ptr(),
        out_is_i32);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mate_cuda_rmsnorm(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    double weight_offset,
    torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && out.is_cuda(),
                "mate_cuda_rmsnorm inputs must be CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(),
                "mate_cuda_rmsnorm inputs must be contiguous");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(out.sizes() == x.sizes() && out.scalar_type() == x.scalar_type(),
                "out must match x shape and dtype");

    const int64_t D = x.size(x.dim() - 1);
    TORCH_CHECK(D > 0 && weight.numel() == D,
                "weight numel must equal x.size(-1)");
    const int64_t rows = x.numel() / D;
    if (rows == 0) return;

    const int w_code = tensor_dtype_code(weight, "weight");
    const float inv_D = 1.0f / static_cast<float>(D);
    const float eps_f = static_cast<float>(eps);
    const float w_offset_f = static_cast<float>(weight_offset);

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (x.scalar_type() == torch::kBFloat16) {
        launch_rmsnorm_typed<at::BFloat16>(
            x.data_ptr<at::BFloat16>(), weight.data_ptr(), w_code,
            rows, static_cast<int32_t>(D), inv_D, eps_f, w_offset_f,
            out.data_ptr<at::BFloat16>(), stream);
    } else if (x.scalar_type() == torch::kFloat16) {
        launch_rmsnorm_typed<at::Half>(
            x.data_ptr<at::Half>(), weight.data_ptr(), w_code,
            rows, static_cast<int32_t>(D), inv_D, eps_f, w_offset_f,
            out.data_ptr<at::Half>(), stream);
    } else if (x.scalar_type() == torch::kFloat32) {
        launch_rmsnorm_typed<float>(
            x.data_ptr<float>(), weight.data_ptr(), w_code,
            rows, static_cast<int32_t>(D), inv_D, eps_f, w_offset_f,
            out.data_ptr<float>(), stream);
    } else {
        TORCH_CHECK(false, "unsupported x dtype for mate_cuda_rmsnorm");
    }
}

void mate_cuda_tree_accept(
    torch::Tensor tree_tokens,
    torch::Tensor tree_parent,
    torch::Tensor verify_argmax,
    int64_t m_tok,
    torch::Tensor out_acc_path_i32,
    torch::Tensor out_emitted_i64,
    torch::Tensor out_meta_i64,
    c10::optional<torch::Tensor> out_packed_i64,
    c10::optional<torch::Tensor> out_n_keep_i32) {
    TORCH_CHECK(tree_tokens.is_cuda() && tree_parent.is_cuda() && verify_argmax.is_cuda() &&
                    out_acc_path_i32.is_cuda() && out_emitted_i64.is_cuda() && out_meta_i64.is_cuda(),
                "mate_cuda_tree_accept tensors must be CUDA tensors");
    TORCH_CHECK(tree_tokens.is_contiguous() && tree_parent.is_contiguous() &&
                    verify_argmax.is_contiguous() && out_acc_path_i32.is_contiguous() &&
                    out_emitted_i64.is_contiguous() && out_meta_i64.is_contiguous(),
                "mate_cuda_tree_accept tensors must be contiguous");
    TORCH_CHECK(m_tok >= 1 && m_tok <= 32,
                "mate_cuda_tree_accept requires 1 <= m_tok <= 32");
    TORCH_CHECK(tree_tokens.scalar_type() == torch::kInt64 || tree_tokens.scalar_type() == torch::kInt32,
                "tree_tokens must be int64 or int32");
    TORCH_CHECK(tree_parent.scalar_type() == torch::kInt32 || tree_parent.scalar_type() == torch::kInt64,
                "tree_parent must be int32 or int64");
    TORCH_CHECK(verify_argmax.scalar_type() == torch::kInt64 || verify_argmax.scalar_type() == torch::kInt32,
                "verify_argmax must be int64 or int32");
    TORCH_CHECK(out_acc_path_i32.scalar_type() == torch::kInt32 && out_acc_path_i32.numel() >= m_tok,
                "out_acc_path_i32 must be int32 with >= m_tok elements");
    TORCH_CHECK(out_emitted_i64.scalar_type() == torch::kInt64 && out_emitted_i64.numel() >= m_tok,
                "out_emitted_i64 must be int64 with >= m_tok elements");
    TORCH_CHECK(out_meta_i64.scalar_type() == torch::kInt64 && out_meta_i64.numel() >= 3,
                "out_meta_i64 must be int64 with >= 3 elements");
    TORCH_CHECK(tree_tokens.numel() >= m_tok && tree_parent.numel() >= m_tok &&
                    verify_argmax.numel() >= m_tok,
                "input tensors must have >= m_tok elements");

    int64_t* packed_ptr = nullptr;
    if (out_packed_i64.has_value() && out_packed_i64->defined() && out_packed_i64->numel() > 0) {
        const auto& pk = *out_packed_i64;
        TORCH_CHECK(pk.is_cuda() && pk.is_contiguous() &&
                        pk.scalar_type() == torch::kInt64 && pk.numel() >= 3 + 2 * m_tok,
                    "out_packed_i64 must be contiguous CUDA int64 with >= 3 + 2 * m_tok elements");
        packed_ptr = pk.data_ptr<int64_t>();
    }
    int32_t* n_keep_ptr = nullptr;
    if (out_n_keep_i32.has_value() && out_n_keep_i32->defined() && out_n_keep_i32->numel() > 0) {
        const auto& nk = *out_n_keep_i32;
        TORCH_CHECK(nk.is_cuda() && nk.is_contiguous() &&
                        nk.scalar_type() == torch::kInt32 && nk.numel() >= 1,
                    "out_n_keep_i32 must be contiguous CUDA int32 with >= 1 element");
        n_keep_ptr = nk.data_ptr<int32_t>();
    }

    const bool tok_is_i32 = (tree_tokens.scalar_type() == torch::kInt32);
    const bool par_is_i32 = (tree_parent.scalar_type() == torch::kInt32);
    const bool argm_is_i32 = (verify_argmax.scalar_type() == torch::kInt32);

    c10::cuda::CUDAGuard device_guard(tree_tokens.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    tree_accept_kernel<<<1, 32, 0, stream>>>(
        tree_tokens.data_ptr(),
        tok_is_i32,
        tree_parent.data_ptr(),
        par_is_i32,
        verify_argmax.data_ptr(),
        argm_is_i32,
        static_cast<int32_t>(m_tok),
        out_acc_path_i32.data_ptr<int32_t>(),
        out_emitted_i64.data_ptr<int64_t>(),
        out_meta_i64.data_ptr<int64_t>(),
        packed_ptr,
        n_keep_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void register_spec_gpu_ops(pybind11::module_& m) {
    m.def(
        "mate_cuda_spec_verify_greedy",
        &mate_cuda_spec_verify_greedy,
        "Zero-host-sync GPU greedy speculative verification",
        pybind11::arg("target_logits"),
        pybind11::arg("draft_ids"),
        pybind11::arg("seq_lens"),
        pybind11::arg("out_tokens"),
        pybind11::arg("out_n_accepted"),
        pybind11::arg("out_next_token"),
        pybind11::arg("scratch_argmax") = c10::nullopt);
    m.def(
        "mate_cuda_spec_verify_stochastic",
        &mate_cuda_spec_verify_stochastic,
        "Zero-host-sync GPU lossless stochastic speculative verification",
        pybind11::arg("target_logits"),
        pybind11::arg("draft_logits"),
        pybind11::arg("draft_ids"),
        pybind11::arg("seq_lens"),
        pybind11::arg("temperature"),
        pybind11::arg("seed"),
        pybind11::arg("step_counter"),
        pybind11::arg("out_tokens"),
        pybind11::arg("out_n_accepted"),
        pybind11::arg("out_next_token"));
    m.def(
        "mate_cuda_gpu_sample_top_p_min_p",
        &mate_cuda_gpu_sample_top_p_min_p,
        "Zero-host-sync GPU Top-P / Min-P / Temperature sampler",
        pybind11::arg("logits"),
        pybind11::arg("temperature"),
        pybind11::arg("top_p"),
        pybind11::arg("min_p"),
        pybind11::arg("seed"),
        pybind11::arg("step_counter"),
        pybind11::arg("out_tokens"));
    m.def(
        "mate_cuda_softcap_gumbel_sample",
        &mate_cuda_softcap_gumbel_sample,
        "Fused 1-pass softcap + Philox Gumbel-max argmax sampler (zero temp allocations, CUDA-Graph safe)",
        pybind11::arg("logits_in"),
        pybind11::arg("softcap"),
        pybind11::arg("temperature"),
        pybind11::arg("seed"),
        pybind11::arg("step_counter"),
        pybind11::arg("out_tokens"),
        pybind11::arg("out_softcapped_logits"),
        pybind11::arg("inv_temp_gpu") = c10::nullopt);
    m.def(
        "mate_cuda_polygraph_update_plan",
        &mate_cuda_polygraph_update_plan,
        "Zero-host-sync GPU update of int32[8] PolyGraph PlanBuffer",
        pybind11::arg("plan_buf"),
        pybind11::arg("active_batch"),
        pybind11::arg("max_batch"),
        pybind11::arg("active_tokens"),
        pybind11::arg("max_tokens"),
        pybind11::arg("active_tiles"),
        pybind11::arg("max_tiles"),
        pybind11::arg("start_pos"),
        pybind11::arg("seq_len"));
    m.def(
        "mate_cuda_polygraph_tile_guard_copy",
        &mate_cuda_polygraph_tile_guard_copy,
        "CUDA-Graph-safe tile-guarded copy reading active_tiles from plan_buf[4]",
        pybind11::arg("src"),
        pybind11::arg("dst"),
        pybind11::arg("plan_buf"));
    m.def(
        "mate_cuda_damoe_select_switch_bucket",
        &mate_cuda_damoe_select_switch_bucket,
        "Compute DA-MoE SWITCH bucket index (0=sparse, 1=medium, 2=dense) on GPU",
        pybind11::arg("active_experts"),
        pybind11::arg("total_experts"),
        pybind11::arg("out_bucket"));
    m.def(
        "mate_cuda_ostinato_budget_horizon",
        &mate_cuda_ostinato_budget_horizon,
        "Zero-host-sync GPU router-budgeted adaptive speculative horizon update in PolyGraph/Ostinato PlanBuffer",
        pybind11::arg("plan_buf"),
        pybind11::arg("router_topk_ids"),
        pybind11::arg("hot_expert_mask"),
        pybind11::arg("max_horizon"),
        pybind11::arg("cold_budget"),
        pybind11::arg("min_horizon") = 1);
    m.def(
        "mate_cuda_int4_gemm",
        &mate_cuda_int4_gemm,
        "Group-32/64/128 half-split INT4 linear + fused Argmax / Top-K epilogue",
        pybind11::arg("x"),
        pybind11::arg("qweight"),
        pybind11::arg("qscale"),
        pybind11::arg("group_size"),
        pybind11::arg("bias") = c10::nullopt,
        pybind11::arg("softcap") = 0.0,
        pybind11::arg("epilogue_mode") = 0,
        pybind11::arg("valid_vocab_size") = 0,
        pybind11::arg("top_k") = 16,
        pybind11::arg("x_q8_u32"),
        pybind11::arg("x_scale"),
        pybind11::arg("x_sum8"),
        pybind11::arg("cta_vals") = c10::nullopt,
        pybind11::arg("cta_idx") = c10::nullopt,
        pybind11::arg("out_y") = c10::nullopt,
        pybind11::arg("out_vals") = c10::nullopt,
        pybind11::arg("out_idx") = c10::nullopt,
        pybind11::arg("d2t") = c10::nullopt);
    m.def(
        "mate_cuda_dflash2_grouped_dynamic_conv",
        &mate_cuda_dflash2_grouped_dynamic_conv,
        "Fused DFlash2 grouped dynamic causal conv (+ optional residual add)",
        pybind11::arg("hidden"),
        pybind11::arg("dyn"),
        pybind11::arg("base_kernel"),
        pybind11::arg("group_size"),
        pybind11::arg("tap_idx") = 0,
        pybind11::arg("residual") = c10::nullopt,
        pybind11::arg("out"));
    m.def(
        "mate_cuda_dflash2_candidate_selector",
        &mate_cuda_dflash2_candidate_selector,
        "Single-CTA zero-sync DFlash2 candidate path selector",
        pybind11::arg("h_proj"),
        pybind11::arg("unary_logits"),
        pybind11::arg("candidates"),
        pybind11::arg("pred_codebook"),
        pybind11::arg("succ_codebook"),
        pybind11::arg("anchor_id_buf"),
        pybind11::arg("temperature") = 0.0,
        pybind11::arg("u_rand") = c10::nullopt,
        pybind11::arg("seed") = 0,
        pybind11::arg("step_counter") = c10::nullopt,
        pybind11::arg("out_tokens"),
        pybind11::arg("out_probs"),
        pybind11::arg("out_sub_probs"));
    m.def(
        "mate_cuda_dflash_rope_kv_append",
        &mate_cuda_dflash_rope_kv_append,
        "Static CUDA-Graph half-split RoPE + valid context/block KV cache writer",
        pybind11::arg("q"),
        pybind11::arg("k_cat"),
        pybind11::arg("v_cat"),
        pybind11::arg("cos_cache"),
        pybind11::arg("sin_cache"),
        pybind11::arg("k_cache"),
        pybind11::arg("v_cache"),
        pybind11::arg("state_i32"),
        pybind11::arg("max_ctx"));
    m.def(
        "mate_cuda_dflash_gqa_attn",
        &mate_cuda_dflash_gqa_attn,
        "Split-KV static CUDA-Graph non-causal GQA attention for HFDFlashDrafter",
        pybind11::arg("q"),
        pybind11::arg("k_cache"),
        pybind11::arg("v_cache"),
        pybind11::arg("state_i32"),
        pybind11::arg("scale"),
        pybind11::arg("sliding_window") = 0,
        pybind11::arg("partial_out"),
        pybind11::arg("partial_m"),
        pybind11::arg("partial_l"),
        pybind11::arg("out"));
    m.def(
        "mate_cuda_dflash2_selector_tree",
        &mate_cuda_dflash2_selector_tree,
        "Single-CTA best-first DFlash2 lattice verify tree builder",
        pybind11::arg("h_proj"),
        pybind11::arg("unary_logits"),
        pybind11::arg("candidates"),
        pybind11::arg("pred_codebook"),
        pybind11::arg("succ_codebook"),
        pybind11::arg("anchor_id_buf"),
        pybind11::arg("tree_temperature") = 1.25,
        pybind11::arg("max_nodes") = 16,
        pybind11::arg("out_tokens"),
        pybind11::arg("out_parent_idx"),
        pybind11::arg("out_pos_offsets"),
        pybind11::arg("out_mask_bits"));
    m.def(
        "mate_cuda_two_level_bf16_rescore",
        &mate_cuda_two_level_bf16_rescore,
        "Two-level exact BF16/FP16 candidate rescore over INT4 top-k + draft tree IDs",
        pybind11::arg("hidden"),
        pybind11::arg("weight"),
        pybind11::arg("bias") = c10::nullopt,
        pybind11::arg("cand_ids"),
        pybind11::arg("extra_ids") = c10::nullopt,
        pybind11::arg("valid_vocab_size") = 0,
        pybind11::arg("softcap") = 0.0,
        pybind11::arg("scratch_scores"),
        pybind11::arg("scratch_ids"),
        pybind11::arg("out_argmax"));
    m.def(
        "mate_cuda_r4kv_compact_batched",
        &mate_cuda_r4kv_compact_batched,
        "Batched all-layers alias-safe R4KV slot compaction in a single CUDA launch",
        pybind11::arg("kp_ptrs"),
        pybind11::arg("vp_ptrs"),
        pybind11::arg("ks_ptrs"),
        pybind11::arg("vs_ptrs"),
        pybind11::arg("path_idx"),
        pybind11::arg("start_pos"),
        pybind11::arg("max_seq_len"),
        pybind11::arg("n_kv_heads"),
        pybind11::arg("kp_stride_elem"),
        pybind11::arg("ks_stride_elem"),
        pybind11::arg("kp_elem_bytes"),
        pybind11::arg("ks_elem_bytes"),
        pybind11::arg("vp_stride_elem") = -1,
        pybind11::arg("n_keep_dev") = c10::nullopt);
    m.def(
        "mate_cuda_gather_layer_taps",
        &mate_cuda_gather_layer_taps,
        "Single-launch zero-allocation gather and concat of target layer taps into out_ctx_buf",
        pybind11::arg("tap_ptrs_i64"),
        pybind11::arg("path_idx_i32"),
        pybind11::arg("n_keep"),
        pybind11::arg("n_taps"),
        pybind11::arg("hidden_dim"),
        pybind11::arg("out_ctx_buf"),
        pybind11::arg("n_keep_dev") = c10::nullopt);
    m.def(
        "mate_cuda_int4_rescore_topk",
        &mate_cuda_int4_rescore_topk,
        "Exact full-K INT4 candidate rescore + sorted Top-K (k <= 16) over C <= 256 candidates",
        pybind11::arg("x"),
        pybind11::arg("qweight"),
        pybind11::arg("qscale"),
        pybind11::arg("group_size"),
        pybind11::arg("bias") = c10::nullopt,
        pybind11::arg("cand_ids"),
        pybind11::arg("valid_vocab_size") = 0,
        pybind11::arg("softcap") = 0.0,
        pybind11::arg("top_k") = 16,
        pybind11::arg("scratch_scores"),
        pybind11::arg("scratch_ids"),
        pybind11::arg("out_vals"),
        pybind11::arg("out_idx"));
    m.def(
        "mate_cuda_rmsnorm",
        &mate_cuda_rmsnorm,
        "Single-kernel CUDA-Graph-safe RMSNorm with optional weight_offset",
        pybind11::arg("x"),
        pybind11::arg("weight"),
        pybind11::arg("eps") = 1e-6,
        pybind11::arg("weight_offset") = 0.0,
        pybind11::arg("out"));
    m.def(
        "mate_cuda_tree_accept",
        &mate_cuda_tree_accept,
        "Single-warp zero-host-sync GPU speculative verify tree acceptance walk",
        pybind11::arg("tree_tokens"),
        pybind11::arg("tree_parent"),
        pybind11::arg("verify_argmax"),
        pybind11::arg("m_tok"),
        pybind11::arg("out_acc_path_i32"),
        pybind11::arg("out_emitted_i64"),
        pybind11::arg("out_meta_i64"),
        pybind11::arg("out_packed_i64") = c10::nullopt,
        pybind11::arg("out_n_keep_i32") = c10::nullopt);
    pybind11::class_<MateCppSuffixTrie>(m, "MateCppSuffixTrie")
        .def(pybind11::init<>())
        .def("reset", &MateCppSuffixTrie::reset)
        .def("observe", &MateCppSuffixTrie::observe, pybind11::arg("tokens"))
        .def("crop", &MateCppSuffixTrie::crop, pybind11::arg("new_len"))
        .def(
            "propose",
            &MateCppSuffixTrie::propose,
            pybind11::arg("max_k"),
            pybind11::arg("min_match_len") = 2,
            pybind11::arg("max_match_len") = 16)
        .def("size", &MateCppSuffixTrie::size);
}

}  // namespace mate_spec_gpu
