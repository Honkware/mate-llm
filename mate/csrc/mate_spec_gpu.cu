#include "mate_spec_gpu.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mate_spec_gpu {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kMaxWarps = kBlockThreads / kWarpSize;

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
__device__ __forceinline__ float load_sanitized_f32(const T* ptr, int64_t idx) {
    float v = load_as_f32<T>(ptr, idx);
    if (isnan(v) || v < -1e30f) return -1e30f;
    if (v > 1e30f) return 1e30f;
    return v;
}

template <typename T>
__device__ __forceinline__ float load_scaled_f32(const T* ptr, int64_t idx, float inv_temp) {
    float v = load_as_f32<T>(ptr, idx);
    if (isnan(v)) return -1e30f;
    float s = v * inv_temp;
    if (isnan(s) || s < -1e30f) return -1e30f;
    if (s > 1e30f) return 1e30f;
    return s;
}

// Counter-based Philox-4x32-10 PRNG for deterministic, graph-safe GPU uniform draws in (0, 1).
__device__ __forceinline__ uint32_t philox_u32(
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
    return c0;
}

__device__ __forceinline__ float philox_uniform(
    uint64_t seed,
    uint64_t step,
    uint32_t b,
    uint32_t pos,
    uint32_t sub) {
    uint32_t bits = philox_u32(seed, step, b, pos, sub);
    // Map to (0, 1) strictly avoiding exact 0.0 and 1.0.
    return (static_cast<float>(bits >> 8) + 0.5f) * (1.0f / 16777216.0f);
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

__device__ __forceinline__ float warp_max(float val) {
    #pragma unroll
    for (int off = kWarpSize / 2; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFU, val, off));
    }
    return val;
}

__device__ __forceinline__ float warp_sum(float val) {
    #pragma unroll
    for (int off = kWarpSize / 2; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFU, val, off);
    }
    return val;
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
__global__ void __launch_bounds__(kBlockThreads) spec_row_argmax_kernel(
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
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
        float v = load_sanitized_f32<T>(row_ptr, i);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    warp_argmax(best_v, best_i);

    __shared__ float s_val[kMaxWarps];
    __shared__ int64_t s_idx[kMaxWarps];
    int lane = threadIdx.x & (kWarpSize - 1);
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < kMaxWarps) ? s_val[lane] : -FLT_MAX;
        int64_t i = (lane < kMaxWarps) ? s_idx[lane] : INT64_MAX;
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
// Computes exact p_j and q_j softmax normalization over V in FP32, performs rejection
// checks for j=0..K-1, and samples exact residual (p - q)_+ or bonus p_K via Gumbel-max
// (exact categorical sampling in a single pass with zero extra workspace).
// Reads step_counter[0] without mutating it; increment_step_counter_kernel runs afterwards.
template <typename T, typename IdT>
__global__ void __launch_bounds__(kBlockThreads) spec_stochastic_verify_kernel(
    const T* __restrict__ target_logits,
    const T* __restrict__ draft_logits,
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
    __shared__ float s_buf[kMaxWarps];
    __shared__ float s_val[kMaxWarps];
    __shared__ int64_t s_idx[kMaxWarps];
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
    const T* t_base = target_logits + b * Kp1 * V;
    const T* d_base = draft_logits + b * K * V;
    const IdT* id_row = draft_ids + b * K;
    int64_t* o_row = out_tokens + b * Kp1;

    int32_t n_acc = 0;
    for (int64_t j = 0; j < K; ++j) {
        const T* t_row = t_base + j * V;
        const T* q_row = d_base + j * V;

        // Pass 1: find max (and argmax for p) of target_logits and draft_logits.
        float p_m = -FLT_MAX;
        int64_t p_arg = 0;
        float q_m = -FLT_MAX;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
            float pv = load_scaled_f32<T>(t_row, i, inv_temp);
            if (pv > p_m || (pv == p_m && i < p_arg)) {
                p_m = pv;
                p_arg = i;
            }
            float qv = load_scaled_f32<T>(q_row, i, inv_temp);
            q_m = fmaxf(q_m, qv);
        }
        warp_argmax(p_m, p_arg);
        q_m = warp_max(q_m);
        if (lane == 0) {
            s_buf[wid] = p_m;
            s_idx[wid] = p_arg;
            s_val[wid] = q_m;
        }
        __syncthreads();
        if (wid == 0) {
            float pm = (lane < kMaxWarps) ? s_buf[lane] : -FLT_MAX;
            int64_t pa = (lane < kMaxWarps) ? s_idx[lane] : INT64_MAX;
            float qm = (lane < kMaxWarps) ? s_val[lane] : -FLT_MAX;
            warp_argmax(pm, pa);
            qm = warp_max(qm);
            if (lane == 0) {
                s_p_max = pm;
                s_p_argmax = pa;
                s_q_max = qm;
            }
        }
        __syncthreads();
        float pm_g = s_p_max;
        float qm_g = s_q_max;

        // Pass 2: exact exp sums for target and draft distributions.
        float p_s = 0.0f;
        float q_s = 0.0f;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
            p_s += expf(load_scaled_f32<T>(t_row, i, inv_temp) - pm_g);
            q_s += expf(load_scaled_f32<T>(q_row, i, inv_temp) - qm_g);
        }
        p_s = warp_sum(p_s);
        q_s = warp_sum(q_s);
        if (lane == 0) {
            s_buf[wid] = p_s;
            s_val[wid] = q_s;
        }
        __syncthreads();
        if (wid == 0) {
            float ps = (lane < kMaxWarps) ? s_buf[lane] : 0.0f;
            float qs = (lane < kMaxWarps) ? s_val[lane] : 0.0f;
            ps = warp_sum(ps);
            qs = warp_sum(qs);
            if (lane == 0) {
                s_p_sum = fmaxf(ps, 1e-30f);
                s_q_sum = fmaxf(qs, 1e-30f);
            }
        }
        __syncthreads();

        // Thread 0 performs exact acceptance test u < min(1, p(d) / q(d)).
        if (threadIdx.x == 0) {
            int64_t d_tok = static_cast<int64_t>(id_row[j]);
            int accept = 0;
            if (d_tok >= 0 && d_tok < V) {
                float p_d = expf(load_scaled_f32<T>(t_row, d_tok, inv_temp) - pm_g) / s_p_sum;
                float q_d = expf(load_scaled_f32<T>(q_row, d_tok, inv_temp) - qm_g) / s_q_sum;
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
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
            float pi = expf(load_scaled_f32<T>(t_row, i, inv_temp) - pm_g) * inv_ps;
            float qi = expf(load_scaled_f32<T>(q_row, i, inv_temp) - qm_g) * inv_qs;
            float diff = pi - qi;
            if (diff > 0.0f) {
                float u = philox_uniform(
                    seed, step, static_cast<uint32_t>(b), static_cast<uint32_t>(j),
                    static_cast<uint32_t>(i + 1));
                float gumbel = -logf(-logf(u));
                float score = logf(diff) + gumbel;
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

    // All K drafts accepted: sample bonus token from target_logits[b, K] via Gumbel-max.
    const T* bonus_row = t_base + K * V;
    float best_score = -FLT_MAX;
    int64_t best_tok = 0;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < V; i += kBlockThreads) {
        float lg = load_scaled_f32<T>(bonus_row, i, inv_temp);
        float u = philox_uniform(
            seed, step, static_cast<uint32_t>(b), static_cast<uint32_t>(K),
            static_cast<uint32_t>(i + 1));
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
    dim3 block_arg(kBlockThreads);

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
        auto q_c = draft_logits.to(t_c.scalar_type()).contiguous();
        auto d_c = draft_ids.contiguous();
        float inv_temp = static_cast<float>(1.0 / temperature);
        uint64_t seed_u64 = static_cast<uint64_t>(seed);

        dim3 grid(static_cast<unsigned int>(B));
        dim3 block(kBlockThreads);

        auto launch_with_id = [&](auto type_tag) {
            using T = decltype(type_tag);
            if (d_c.scalar_type() == torch::kInt64) {
                spec_stochastic_verify_kernel<T, int64_t><<<grid, block, 0, stream>>>(
                    t_c.data_ptr<T>(), q_c.data_ptr<T>(), d_c.data_ptr<int64_t>(),
                    seq_lens.data_ptr<int32_t>(), inv_temp, seed_u64,
                    step_counter.data_ptr<int64_t>(), out_tokens.data_ptr<int64_t>(),
                    out_n_accepted.data_ptr<int32_t>(), out_next_token.data_ptr<int64_t>(), B, K, V);
            } else if (d_c.scalar_type() == torch::kInt32) {
                spec_stochastic_verify_kernel<T, int32_t><<<grid, block, 0, stream>>>(
                    t_c.data_ptr<T>(), q_c.data_ptr<T>(), d_c.data_ptr<int32_t>(),
                    seq_lens.data_ptr<int32_t>(), inv_temp, seed_u64,
                    step_counter.data_ptr<int64_t>(), out_tokens.data_ptr<int64_t>(),
                    out_n_accepted.data_ptr<int32_t>(), out_next_token.data_ptr<int64_t>(), B, K, V);
            } else {
                TORCH_CHECK(false, "draft_ids must be int32 or int64");
            }
        };

        if (t_c.scalar_type() == torch::kFloat32) {
            launch_with_id(float{});
        } else if (t_c.scalar_type() == torch::kBFloat16) {
            launch_with_id(at::BFloat16{});
        } else if (t_c.scalar_type() == torch::kFloat16) {
            launch_with_id(at::Half{});
        } else {
            TORCH_CHECK(false, "unsupported logits dtype");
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
