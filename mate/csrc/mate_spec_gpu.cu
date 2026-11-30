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
    torch::Tensor out_next_token) {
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
    auto row_argmax = torch::empty(
        {B * Kp1},
        torch::TensorOptions().dtype(torch::kInt64).device(target_logits.device()));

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
        pybind11::arg("out_next_token"));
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
