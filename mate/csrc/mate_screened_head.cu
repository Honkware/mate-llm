// Standalone CUDA translation unit for Bit-Exact Two-Stage Cauchy-Schwarz
// Interval-Screened Trellis LM-Head (sm_89 + sm_120a, zero local stack spills).
#include "mate_screened_head.cuh"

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

namespace mate_screened_head {

static constexpr int SCREEN_WARPS = 4;
static constexpr int SCREEN_THREADS = 128;
static constexpr int SCREEN_MAX_K = 64;
static constexpr int SCREEN_MAX_CTAS = 128;

// ---------------------------------------------------------------------------
// Low-level PTX load, bit-window, DP4A, and CPTC decode helpers (STACK == 0)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t sh_funnelshift_r(
    uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, shift);
#else
    shift &= 31u;
    return (shift == 0u) ? lo : ((lo >> shift) | (hi << (32u - shift)));
#endif
}

__device__ __forceinline__ uint4 sh_ldg_weight_na_u4(const uint4* __restrict__ ptr) {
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
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t sh_ldg_weight_na_u32(const uint32_t* __restrict__ ptr) {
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

__device__ __forceinline__ uint4 sh_ldg_act_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return *ptr;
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

__device__ __forceinline__ float sh_ldg_scale_opt(
    const void* __restrict__ ptr, int64_t idx, bool is_fp16) {
    if (is_fp16) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ uint32_t sh_pack_u8x4(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
}

__device__ __forceinline__ int32_t sh_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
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

__device__ __forceinline__ float sh_decode_ih4_dp4a(uint32_t q, uint32_t mult) {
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

__device__ __forceinline__ float sh_decode_cptc_lut64(
    uint32_t q, uint32_t a0, uint32_t a1, const float* __restrict__ lut64) {
    const uint32_t x0 = ((q * a0) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((q * a1) & 0xFFFFu) >> 10;
    const uint32_t idx = x0 + x1;
    const uint32_t is_neg = static_cast<uint32_t>(idx >= 64u);
    const uint32_t lut_i = is_neg ? (126u - idx) : idx;
    const uint32_t bits_v = __float_as_uint(lut64[lut_i]) ^ (is_neg << 31);
    return __uint_as_float(bits_v);
}

__device__ __forceinline__ float sh_apply_softcap(float z, float softcap) {
    return (softcap > 0.0f) ? (softcap * tanhf(z / softcap)) : z;
}

__device__ __forceinline__ bool sh_cand_better(
    float val_a, int32_t idx_a, float val_b, int32_t idx_b) {
    if (idx_a < 0) return false;
    if (idx_b < 0) return true;
    if (val_a > val_b) return true;
    if (val_a < val_b) return false;
    return idx_a < idx_b;
}

__device__ __forceinline__ float sh_warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t sh_warp_reduce_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ __half sh_f32_to_fp16_round_up_nonneg(float v) {
    if (v <= 0.0f) {
        return __float2half(0.0f);
    }
    __half h = __float2half_ru(v);
    float hf = __half2float(h);
    if (hf < v && isfinite(hf)) {
        uint16_t bits_h = __half_as_ushort(h);
        if (bits_h < 0x7BFFu) {
            h = __ushort_as_half(static_cast<uint16_t>(bits_h + 1u));
        }
    }
    return h;
}

template <int LUT_MODE>
struct ShLutStorage;

template <>
struct ShLutStorage<0> {
    uint8_t state_i8[1024];  // L <= 10
};

template <>
struct ShLutStorage<2> {
    float lut64[64];         // L = 11..16
};

template <int LUT_MODE>
__device__ __forceinline__ void sh_init_trellis_lut(
    ShLutStorage<LUT_MODE>& lut_smem,
    const float* __restrict__ lut_f32,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    int tid) {
    if constexpr (LUT_MODE == 0) {
        const int n_states = 1 << trellis_depth;
        for (int q = tid; q < n_states; q += SCREEN_THREADS) {
            const float val = is_ih4
                ? sh_decode_ih4_dp4a(static_cast<uint32_t>(q), ih4_mult)
                : sh_decode_cptc_lut64(static_cast<uint32_t>(q), a0, a1, lut_f32);
            int qi = static_cast<int>(rintf(val * inv_w));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            lut_smem.state_i8[q] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else {
        if (tid < 64) {
            lut_smem.lut64[tid] = lut_f32[tid];
        }
    }
}

template <int LUT_MODE>
__device__ __forceinline__ uint32_t sh_state_to_u8(
    uint32_t q,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    const ShLutStorage<LUT_MODE>& lut_smem) {
    if constexpr (LUT_MODE == 0) {
        return static_cast<uint32_t>(lut_smem.state_i8[q]);
    } else {
        const float val = is_ih4
            ? sh_decode_ih4_dp4a(q, ih4_mult)
            : sh_decode_cptc_lut64(q, a0, a1, lut_smem.lut64);
        int qi = static_cast<int>(rintf(val * inv_w));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    }
}

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__device__ __forceinline__ uint32_t sh_extract_quad_i8_smem(
    const uint32_t* tile_smem,
    int rr,
    int k,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    const ShLutStorage<LUT_MODE>& lut_smem) {
    constexpr int TOTAL_BITS = 256 * BITS;
    constexpr int WORDS_PER_TILE = 8 * BITS;

    int bit_pos = (rr * SUBSPACE_DIM + k) * BITS - m_bits;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int w0_idx = bit_pos >> 5;
    const int w1_idx = (w0_idx + 1 < WORDS_PER_TILE) ? (w0_idx + 1) : 0;
    const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31);

    const uint32_t w0 = tile_smem[w0_idx];
    const uint32_t w1 = tile_smem[w1_idx];
    const uint32_t win_lo = sh_funnelshift_r(w0, w1, b_off);

    uint32_t q0, q1, q2, q3;
    if constexpr (BITS <= 5 || LUT_MODE == 0) {
        q0 = win_lo & u_mask;
        q1 = (win_lo >> BITS) & u_mask;
        q2 = (win_lo >> (2 * BITS)) & u_mask;
        q3 = (win_lo >> (3 * BITS)) & u_mask;
    } else {
        const int w2_idx = (w1_idx + 1 < WORDS_PER_TILE) ? (w1_idx + 1) : 0;
        const uint32_t w2 = tile_smem[w2_idx];
        const uint32_t win_hi = sh_funnelshift_r(w1, w2, b_off);
        q0 = win_lo & u_mask;
        q1 = (win_lo >> 6) & u_mask;
        q2 = (win_lo >> 12) & u_mask;
        q3 = sh_funnelshift_r(win_lo, win_hi, 18u) & u_mask;
    }

    const uint32_t b0 = sh_state_to_u8<LUT_MODE>(q0, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem);
    const uint32_t b1 = sh_state_to_u8<LUT_MODE>(q1, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem);
    const uint32_t b2 = sh_state_to_u8<LUT_MODE>(q2, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem);
    const uint32_t b3 = sh_state_to_u8<LUT_MODE>(q3, a0, a1, ih4_mult, is_ih4, inv_w, lut_smem);
    return sh_pack_u8x4(b0, b1, b2, b3);
}

// Warp-cooperative exact trellis DP4A dot product for a single row_id.
// Returns exact score on lane 0 (and broadcasts to all lanes).
template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__device__ __forceinline__ float sh_eval_exact_trellis_row_dp4a(
    int row_id,
    const int8_t* __restrict__ x_row_i8,
    const void* __restrict__ x_scales,
    int64_t xsc_row_off,
    bool x_scales_fp16,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    bool w_scales_fp16,
    uint32_t* sh_tile_u32,
    int n_groups,
    int m_bits,
    uint32_t u_mask,
    uint32_t a0,
    uint32_t a1,
    uint32_t ih4_mult,
    bool is_ih4,
    float inv_w,
    float w_code_scale,
    const ShLutStorage<LUT_MODE>& lut_smem,
    int lane) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int U4_PER_TILE = 2 * BITS;
    constexpr int QUADS_PER_GROUP = SUBSPACE_DIM / 4;

    const int p = row_id / TILE_ROWS;
    const int rr = row_id - p * TILE_ROWS;
    const int64_t tile_base = static_cast<int64_t>(p) * n_groups;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const uint32_t* tile_ptr = packed_u32 + (tile_base + g) * WORDS_PER_TILE;
        if (lane < U4_PER_TILE) {
            const uint4 v = sh_ldg_weight_na_u4(
                reinterpret_cast<const uint4*>(tile_ptr) + lane);
            sh_tile_u32[lane * 4 + 0] = v.x;
            sh_tile_u32[lane * 4 + 1] = v.y;
            sh_tile_u32[lane * 4 + 2] = v.z;
            sh_tile_u32[lane * 4 + 3] = v.w;
        }
        __syncwarp();

        int32_t idot = 0;
        if (lane < QUADS_PER_GROUP) {
            const uint32_t wq = sh_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                sh_tile_u32, rr, lane * 4, m_bits, u_mask, a0, a1, ih4_mult,
                is_ih4, inv_w, lut_smem);
            const uint32_t xq = *reinterpret_cast<const uint32_t*>(
                x_row_i8 + g * SUBSPACE_DIM + lane * 4);
            idot = sh_dp4a_s8(wq, xq, 0);
        }
        idot = sh_warp_reduce_sum_i32(idot);
        if (lane == 0) {
            const float xs = sh_ldg_scale_opt(x_scales, xsc_row_off + g, x_scales_fp16);
            const float ws = sh_ldg_scale_opt(tile_scales, tile_base + g, w_scales_fp16);
            acc = fmaf(static_cast<float>(idot), ws * xs * w_code_scale, acc);
        }
        __syncwarp();
    }
    return __shfl_sync(0xFFFFFFFFu, acc, 0);
}

// ---------------------------------------------------------------------------
// Kernel 0: Offline / load-time coarse plane + rounded-up FP16 err_norm builder
// ---------------------------------------------------------------------------

template <int SUBSPACE_DIM, int BITS, int LUT_MODE, int COARSE_BITS>
__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_head_build_index_kernel(
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    uint8_t* __restrict__ coarse_packed,
    __half* __restrict__ coarse_scales,
    __half* __restrict__ err_norms,
    int vocab_size,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool w_scales_fp16) {
    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int WORDS_PER_TILE = 8 * BITS;
    constexpr int U4_PER_TILE = 2 * BITS;
    constexpr int ELEMS_PER_LANE = SUBSPACE_DIM / 32;  // 4 for B=128, 2 for B=64
    constexpr int BYTES_PER_GROUP = (SUBSPACE_DIM * COARSE_BITS) / 8;

    __shared__ ShLutStorage<LUT_MODE> lut_smem;
    __shared__ uint32_t sh_tile_u32_all[SCREEN_WARPS][WORDS_PER_TILE];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;

    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;
    const float w_code_scale = is_ih4
        ? ((510.0f / 127.0f) * lut0_val)
        : (max_abs / 127.0f);

    sh_init_trellis_lut<LUT_MODE>(
        lut_smem, lut_f32, trellis_depth, a0, a1, ih4_mult, is_ih4, inv_w, tid);
    __syncthreads();

    const int row_id = static_cast<int>(blockIdx.x) * SCREEN_WARPS + w;
    if (row_id >= vocab_size) {
        return;
    }

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;
    const int p = row_id / TILE_ROWS;
    const int rr = row_id - p * TILE_ROWS;
    const int64_t tile_base = static_cast<int64_t>(p) * n_groups;
    const int64_t row_bytes_stride = static_cast<int64_t>(n_groups) * BYTES_PER_GROUP;
    uint32_t* sh_tile_u32 = sh_tile_u32_all[w];

    for (int g = 0; g < n_groups; ++g) {
        const uint32_t* tile_ptr = packed_u32 + (tile_base + g) * WORDS_PER_TILE;
        if (lane < U4_PER_TILE) {
            const uint4 v = sh_ldg_weight_na_u4(
                reinterpret_cast<const uint4*>(tile_ptr) + lane);
            sh_tile_u32[lane * 4 + 0] = v.x;
            sh_tile_u32[lane * 4 + 1] = v.y;
            sh_tile_u32[lane * 4 + 2] = v.z;
            sh_tile_u32[lane * 4 + 3] = v.w;
        }
        __syncwarp();

        const float ws = sh_ldg_scale_opt(tile_scales, tile_base + g, w_scales_fp16) * w_code_scale;
        float wv[ELEMS_PER_LANE];
        if constexpr (SUBSPACE_DIM == 128) {
            const uint32_t wq = sh_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                sh_tile_u32, rr, lane * 4, m_bits, u_mask, a0, a1, ih4_mult,
                is_ih4, inv_w, lut_smem);
            wv[0] = static_cast<float>(static_cast<int8_t>(wq & 0xFFu)) * ws;
            wv[1] = static_cast<float>(static_cast<int8_t>((wq >> 8) & 0xFFu)) * ws;
            wv[2] = static_cast<float>(static_cast<int8_t>((wq >> 16) & 0xFFu)) * ws;
            wv[3] = static_cast<float>(static_cast<int8_t>((wq >> 24) & 0xFFu)) * ws;
        } else {
            const int k_base = lane * 2;
            const int k_quad = k_base & ~3;
            const uint32_t wq = sh_extract_quad_i8_smem<SUBSPACE_DIM, BITS, LUT_MODE>(
                sh_tile_u32, rr, k_quad, m_bits, u_mask, a0, a1, ih4_mult,
                is_ih4, inv_w, lut_smem);
            const int sh = (k_base & 2) ? 16 : 0;
            wv[0] = static_cast<float>(static_cast<int8_t>((wq >> sh) & 0xFFu)) * ws;
            wv[1] = static_cast<float>(static_cast<int8_t>((wq >> (sh + 8)) & 0xFFu)) * ws;
        }

        if constexpr (COARSE_BITS == 2) {
            float sum_sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                sum_sq = fmaf(wv[j], wv[j], sum_sq);
            }
            sum_sq = sh_warp_reduce_sum_f32(sum_sq);
            float s = 0.0f;
            if (lane == 0) {
                s = sqrtf(sum_sq * (1.0f / static_cast<float>(SUBSPACE_DIM))) * 0.4979f;
            }
            s = __shfl_sync(0xFFFFFFFFu, s, 0);

            int qi[ELEMS_PER_LANE];
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const float t2 = 2.0f * s;
                float num = 0.0f;
                float den = 0.0f;
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                    const float x = wv[j];
                    const int q = (x < -t2) ? -3 : ((x < 0.0f) ? -1 : ((x < t2) ? 1 : 3));
                    qi[j] = q;
                    const float qf = static_cast<float>(q);
                    num = fmaf(x, qf, num);
                    den = fmaf(qf, qf, den);
                }
                num = sh_warp_reduce_sum_f32(num);
                den = sh_warp_reduce_sum_f32(den);
                if (lane == 0) {
                    s = (den > 0.0f) ? fmaxf(num / den, 0.0f) : 0.0f;
                }
                s = __shfl_sync(0xFFFFFFFFu, s, 0);
            }

            const __half s_h = __float2half(s);
            const float s_eff = __half2float(s_h);
            float err_sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                const float diff = wv[j] - static_cast<float>(qi[j]) * s_eff;
                err_sq = fmaf(diff, diff, err_sq);
            }
            err_sq = sh_warp_reduce_sum_f32(err_sq);
            if (lane == 0) {
                const int64_t g_off = static_cast<int64_t>(row_id) * n_groups + g;
                coarse_scales[g_off] = s_h;
                err_norms[g_off] = sh_f32_to_fp16_round_up_nonneg(sqrtf(fmaxf(err_sq, 0.0f)));
            }

            const int64_t dst_base = static_cast<int64_t>(row_id) * row_bytes_stride +
                                     static_cast<int64_t>(g) * BYTES_PER_GROUP;
            if constexpr (SUBSPACE_DIM == 128) {
                const uint32_t c0 = static_cast<uint32_t>((qi[0] + 3) >> 1);
                const uint32_t c1 = static_cast<uint32_t>((qi[1] + 3) >> 1);
                const uint32_t c2 = static_cast<uint32_t>((qi[2] + 3) >> 1);
                const uint32_t c3 = static_cast<uint32_t>((qi[3] + 3) >> 1);
                coarse_packed[dst_base + lane] =
                    static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
            } else {
                const uint32_t c0 = static_cast<uint32_t>((qi[0] + 3) >> 1);
                const uint32_t c1 = static_cast<uint32_t>((qi[1] + 3) >> 1);
                const uint32_t nib = c0 | (c1 << 2);
                const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
                if ((lane & 1) == 0) {
                    coarse_packed[dst_base + (lane >> 1)] =
                        static_cast<uint8_t>(nib | (peer << 4));
                }
            }
        } else {
            // COARSE_BITS == 1: {-1, +1} sign plane + mean(|w|) FP16 scale.
            float sum_abs = 0.0f;
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                sum_abs += fabsf(wv[j]);
            }
            sum_abs = sh_warp_reduce_sum_f32(sum_abs);
            float s = 0.0f;
            if (lane == 0) {
                s = sum_abs * (1.0f / static_cast<float>(SUBSPACE_DIM));
            }
            s = __shfl_sync(0xFFFFFFFFu, s, 0);

            const __half s_h = __float2half(s);
            const float s_eff = __half2float(s_h);
            float err_sq = 0.0f;
            uint32_t bits_local = 0u;
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                const bool pos = (wv[j] >= 0.0f);
                const float qf = pos ? 1.0f : -1.0f;
                const float diff = wv[j] - qf * s_eff;
                err_sq = fmaf(diff, diff, err_sq);
                if (pos) {
                    bits_local |= (1u << j);
                }
            }
            err_sq = sh_warp_reduce_sum_f32(err_sq);
            if (lane == 0) {
                const int64_t g_off = static_cast<int64_t>(row_id) * n_groups + g;
                coarse_scales[g_off] = s_h;
                err_norms[g_off] = sh_f32_to_fp16_round_up_nonneg(sqrtf(fmaxf(err_sq, 0.0f)));
            }

            const int64_t dst_base = static_cast<int64_t>(row_id) * row_bytes_stride +
                                     static_cast<int64_t>(g) * BYTES_PER_GROUP;
            if constexpr (SUBSPACE_DIM == 128) {
                const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, bits_local, 1);
                if ((lane & 1) == 0) {
                    coarse_packed[dst_base + (lane >> 1)] =
                        static_cast<uint8_t>(bits_local | (peer << 4));
                }
            } else {
                const uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, bits_local, 1);
                const uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, bits_local, 2);
                const uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, bits_local, 3);
                if ((lane & 3) == 0) {
                    coarse_packed[dst_base + (lane >> 2)] =
                        static_cast<uint8_t>(bits_local | (p1 << 2) | (p2 << 4) | (p3 << 6));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Per-group L2 norms ||x_g||_2 and per-batch counter initialization
// ---------------------------------------------------------------------------

template <int SUBSPACE_DIM>
__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_head_x_norms_init_kernel(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    bool x_scales_fp16,
    float* __restrict__ x_norms,
    int32_t* __restrict__ cand_counts,
    int batch_m,
    int padded_in) {
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch_m) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = padded_in / SUBSPACE_DIM;
    constexpr int QUADS_PER_GROUP = SUBSPACE_DIM / 4;

    if (tid == 0) {
        cand_counts[m_idx] = 0;
    }

    const int8_t* x_row = x_i8 + static_cast<int64_t>(m_idx) * padded_in;
    const int64_t xsc_off = static_cast<int64_t>(m_idx) * n_groups;

    for (int g = w; g < n_groups; g += SCREEN_WARPS) {
        int32_t sq = 0;
        if (lane < QUADS_PER_GROUP) {
            const uint32_t xq = *reinterpret_cast<const uint32_t*>(
                x_row + g * SUBSPACE_DIM + lane * 4);
            sq = sh_dp4a_s8(xq, xq, 0);
        }
        sq = sh_warp_reduce_sum_i32(sq);
        if (lane == 0) {
            const float xs = sh_ldg_scale_opt(x_scales, xsc_off + g, x_scales_fp16);
            x_norms[xsc_off + g] = sqrtf(static_cast<float>(sq)) * fabsf(xs);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (Stage 1): Coarse Screen + exact Cauchy-Schwarz [lb, ub] intervals
// ---------------------------------------------------------------------------

template <int SUBSPACE_DIM, int COARSE_BITS>
__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_head_stage1_coarse_kernel(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    const float* __restrict__ x_norms,
    const uint8_t* __restrict__ coarse_packed,
    const __half* __restrict__ coarse_scales,
    const __half* __restrict__ err_norms,
    float* __restrict__ row_ub,
    float* __restrict__ cta_top_c_vals,
    int32_t* __restrict__ cta_top_c_idxs,
    float* __restrict__ cta_top_lb_vals,
    int batch_m,
    int vocab_size,
    int padded_in,
    bool x_scales_fp16,
    int k_eff) {
    // 100% 128B warp-coalesced uint32_t loads across groups:
    //   COARSE_BITS==2, B=128: 8 lanes/group -> 4 groups/step
    //   COARSE_BITS==2, B=64 : 4 lanes/group -> 8 groups/step
    //   COARSE_BITS==1, B=128: 4 lanes/group -> 8 groups/step
    //   COARSE_BITS==1, B=64 : 2 lanes/group -> 16 groups/step
    constexpr int U32_PER_GROUP = (SUBSPACE_DIM * COARSE_BITS) / 32;
    constexpr int LANES_PER_GRP = U32_PER_GROUP;
    constexpr int GROUPS_PER_STEP = 32 / LANES_PER_GRP;

    __shared__ uint32_t sh_lut2b[COARSE_BITS == 2 ? 256 : 1];
    __shared__ uint32_t sh_lut1b[COARSE_BITS == 1 ? 16 : 1];
    __shared__ float sh_top_c_val[SCREEN_MAX_K];
    __shared__ int32_t sh_top_c_idx[SCREEN_MAX_K];
    __shared__ float sh_top_lb_val[SCREEN_MAX_K];
    __shared__ float sh_cand_c_val[SCREEN_WARPS];
    __shared__ int32_t sh_cand_c_idx[SCREEN_WARPS];
    __shared__ float sh_cand_lb_val[SCREEN_WARPS];
    __shared__ float sh_min_c_val;
    __shared__ int32_t sh_min_c_idx;
    __shared__ int sh_min_c_pos;
    __shared__ float sh_min_lb_val;
    __shared__ int sh_min_lb_pos;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int cta_id = static_cast<int>(blockIdx.x);
    const int num_ctas = static_cast<int>(gridDim.x);
    const int m_idx = static_cast<int>(blockIdx.y);
    if (m_idx >= batch_m) {
        return;
    }

    if constexpr (COARSE_BITS == 2) {
        for (int b = tid; b < 256; b += SCREEN_THREADS) {
            const int8_t v0 = static_cast<int8_t>(2 * ((b >> 0) & 3) - 3);
            const int8_t v1 = static_cast<int8_t>(2 * ((b >> 2) & 3) - 3);
            const int8_t v2 = static_cast<int8_t>(2 * ((b >> 4) & 3) - 3);
            const int8_t v3 = static_cast<int8_t>(2 * ((b >> 6) & 3) - 3);
            sh_lut2b[b] = sh_pack_u8x4(
                static_cast<uint8_t>(v0), static_cast<uint8_t>(v1),
                static_cast<uint8_t>(v2), static_cast<uint8_t>(v3));
        }
    } else {
        if (tid < 16) {
            const int8_t v0 = (tid & 1) ? 1 : -1;
            const int8_t v1 = (tid & 2) ? 1 : -1;
            const int8_t v2 = (tid & 4) ? 1 : -1;
            const int8_t v3 = (tid & 8) ? 1 : -1;
            sh_lut1b[tid] = sh_pack_u8x4(
                static_cast<uint8_t>(v0), static_cast<uint8_t>(v1),
                static_cast<uint8_t>(v2), static_cast<uint8_t>(v3));
        }
    }

    const bool top1_only = (k_eff <= 1);
    if (!top1_only) {
        if (tid < SCREEN_MAX_K) {
            sh_top_c_val[tid] = -1e30f;
            sh_top_c_idx[tid] = -1;
            sh_top_lb_val[tid] = -1e30f;
        }
        if (tid == 0) {
            sh_min_c_val = -1e30f;
            sh_min_c_idx = -1;
            sh_min_c_pos = 0;
            sh_min_lb_val = -1e30f;
            sh_min_lb_pos = 0;
        }
    }
    __syncthreads();

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int64_t row_u32_stride = static_cast<int64_t>(n_groups) * U32_PER_GROUP;
    const uint32_t* coarse_u32 = reinterpret_cast<const uint32_t*>(coarse_packed);
    const int8_t* x_row = x_i8 + static_cast<int64_t>(m_idx) * padded_in;
    const int64_t xsc_off = static_cast<int64_t>(m_idx) * n_groups;
    float* row_ub_m = row_ub + static_cast<int64_t>(m_idx) * vocab_size;

    const int grp_in_warp = lane / LANES_PER_GRP;
    const int seg = lane & (LANES_PER_GRP - 1);

    float best_c_val = -1e30f;
    int32_t best_c_idx = -1;
    float best_lb_val = -1e30f;

    const int total_warps = num_ctas * SCREEN_WARPS;
    for (int r_base = cta_id * SCREEN_WARPS; r_base < vocab_size; r_base += total_warps) {
        const int r = r_base + w;
        const bool r_valid = (r < vocab_size);

        float s_coarse = 0.0f;
        float rad = 0.0f;

        if (r_valid) {
            const uint32_t* c_row = coarse_u32 + static_cast<int64_t>(r) * row_u32_stride;
            const int64_t rg_base = static_cast<int64_t>(r) * n_groups;

            for (int g_base = 0; g_base < n_groups; g_base += GROUPS_PER_STEP) {
                const int g = g_base + grp_in_warp;
                int32_t idot = 0;
                if (g < n_groups) {
                    const uint32_t c_u32 = sh_ldg_weight_na_u32(
                        c_row + static_cast<int64_t>(g) * U32_PER_GROUP + seg);
                    if constexpr (COARSE_BITS == 2) {
                        const uint4 x_u4 = sh_ldg_act_u4(
                            reinterpret_cast<const uint4*>(
                                x_row + g * SUBSPACE_DIM + seg * 16));
                        idot = sh_dp4a_s8(sh_lut2b[c_u32 & 0xFFu], x_u4.x, 0);
                        idot = sh_dp4a_s8(sh_lut2b[(c_u32 >> 8) & 0xFFu], x_u4.y, idot);
                        idot = sh_dp4a_s8(sh_lut2b[(c_u32 >> 16) & 0xFFu], x_u4.z, idot);
                        idot = sh_dp4a_s8(sh_lut2b[(c_u32 >> 24) & 0xFFu], x_u4.w, idot);
                    } else {
                        const int col_off = g * SUBSPACE_DIM + seg * 32;
                        const uint4 x0 = sh_ldg_act_u4(
                            reinterpret_cast<const uint4*>(x_row + col_off));
                        const uint4 x1 = sh_ldg_act_u4(
                            reinterpret_cast<const uint4*>(x_row + col_off + 16));
                        idot = sh_dp4a_s8(sh_lut1b[c_u32 & 0xFu], x0.x, 0);
                        idot = sh_dp4a_s8(sh_lut1b[(c_u32 >> 4) & 0xFu], x0.y, idot);
                        idot = sh_dp4a_s8(sh_lut1b[(c_u32 >> 8) & 0xFu], x0.z, idot);
                        idot = sh_dp4a_s8(sh_lut1b[(c_u32 >> 12) & 0xFu], x0.w, idot);
                        idot = sh_dp4a_s8(sh_lut1b[(c_u32 >> 16) & 0xFu], x1.x, idot);
                        idot = sh_dp4a_s8(sh_lut1b[(c_u32 >> 20) & 0xFu], x1.y, idot);
                        idot = sh_dp4a_s8(sh_lut1b[(c_u32 >> 24) & 0xFu], x1.z, idot);
                        idot = sh_dp4a_s8(sh_lut1b[(c_u32 >> 28) & 0xFu], x1.w, idot);
                    }
                }

                #pragma unroll
                for (int off = LANES_PER_GRP >> 1; off >= 1; off >>= 1) {
                    idot += __shfl_down_sync(0xFFFFFFFFu, idot, off);
                }

                if (seg == 0 && g < n_groups) {
                    const float cs = __half2float(coarse_scales[rg_base + g]);
                    const float xs = sh_ldg_scale_opt(x_scales, xsc_off + g, x_scales_fp16);
                    const float en = __half2float(err_norms[rg_base + g]);
                    const float xn = x_norms[xsc_off + g];
                    s_coarse = fmaf(static_cast<float>(idot), cs * xs, s_coarse);
                    rad = fmaf(en, xn, rad);
                }
            }

            s_coarse = sh_warp_reduce_sum_f32(s_coarse);
            rad = sh_warp_reduce_sum_f32(rad);
        }

        const float rad_safe = rad * (1.0f + 1e-5f) + 1e-5f * (fabsf(s_coarse) + 1.0f);
        const float ub = s_coarse + rad_safe;
        const float lb = s_coarse - rad_safe;

        if (r_valid && lane == 0) {
            row_ub_m[r] = ub;
            if (top1_only) {
                if (sh_cand_better(s_coarse, r, best_c_val, best_c_idx)) {
                    best_c_val = s_coarse;
                    best_c_idx = r;
                }
                if (lb > best_lb_val) {
                    best_lb_val = lb;
                }
            }
        }

        if (!top1_only) {
            int beat = 0;
            if (lane == 0) {
                sh_cand_c_val[w] = r_valid ? s_coarse : -1e30f;
                sh_cand_c_idx[w] = r_valid ? r : -1;
                sh_cand_lb_val[w] = r_valid ? lb : -1e30f;
                if (r_valid && (sh_cand_better(s_coarse, r, sh_min_c_val, sh_min_c_idx) ||
                                lb > sh_min_lb_val)) {
                    beat = 1;
                }
            }
            if (__syncthreads_or(beat)) {
                if (tid == 0) {
                    for (int c = 0; c < SCREEN_WARPS; ++c) {
                        const float cv = sh_cand_c_val[c];
                        const int32_t ci = sh_cand_c_idx[c];
                        if (ci >= 0 && sh_cand_better(cv, ci, sh_min_c_val, sh_min_c_idx)) {
                            sh_top_c_val[sh_min_c_pos] = cv;
                            sh_top_c_idx[sh_min_c_pos] = ci;
                            int worst = 0;
                            float wv = sh_top_c_val[0];
                            int32_t wi = sh_top_c_idx[0];
                            for (int j = 1; j < k_eff; ++j) {
                                if (sh_cand_better(wv, wi, sh_top_c_val[j], sh_top_c_idx[j])) {
                                    worst = j;
                                    wv = sh_top_c_val[j];
                                    wi = sh_top_c_idx[j];
                                }
                            }
                            sh_min_c_pos = worst;
                            sh_min_c_val = wv;
                            sh_min_c_idx = wi;
                        }
                        const float lv = sh_cand_lb_val[c];
                        if (ci >= 0 && lv > sh_min_lb_val) {
                            sh_top_lb_val[sh_min_lb_pos] = lv;
                            int worst = 0;
                            float wv = sh_top_lb_val[0];
                            for (int j = 1; j < k_eff; ++j) {
                                if (sh_top_lb_val[j] < wv) {
                                    worst = j;
                                    wv = sh_top_lb_val[j];
                                }
                            }
                            sh_min_lb_pos = worst;
                            sh_min_lb_val = wv;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (top1_only) {
        if (lane == 0) {
            sh_cand_c_val[w] = best_c_val;
            sh_cand_c_idx[w] = best_c_idx;
            sh_cand_lb_val[w] = best_lb_val;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_cand_c_val[0];
            int32_t bi = sh_cand_c_idx[0];
            float blb = sh_cand_lb_val[0];
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_cand_better(sh_cand_c_val[i], sh_cand_c_idx[i], bv, bi)) {
                    bv = sh_cand_c_val[i];
                    bi = sh_cand_c_idx[i];
                }
                if (sh_cand_lb_val[i] > blb) {
                    blb = sh_cand_lb_val[i];
                }
            }
            const int64_t out_off = static_cast<int64_t>(m_idx) * num_ctas + cta_id;
            cta_top_c_vals[out_off] = bv;
            cta_top_c_idxs[out_off] = bi;
            cta_top_lb_vals[out_off] = blb;
        }
    } else {
        if (tid == 0) {
            for (int i = 1; i < k_eff; ++i) {
                const float kv = sh_top_c_val[i];
                const int32_t ki = sh_top_c_idx[i];
                int j = i - 1;
                while (j >= 0 && sh_cand_better(kv, ki, sh_top_c_val[j], sh_top_c_idx[j])) {
                    sh_top_c_val[j + 1] = sh_top_c_val[j];
                    sh_top_c_idx[j + 1] = sh_top_c_idx[j];
                    --j;
                }
                sh_top_c_val[j + 1] = kv;
                sh_top_c_idx[j + 1] = ki;

                const float lv = sh_top_lb_val[i];
                int jl = i - 1;
                while (jl >= 0 && lv > sh_top_lb_val[jl]) {
                    sh_top_lb_val[jl + 1] = sh_top_lb_val[jl];
                    --jl;
                }
                sh_top_lb_val[jl + 1] = lv;
            }
            const int64_t base_off =
                (static_cast<int64_t>(m_idx) * num_ctas + cta_id) * k_eff;
            for (int i = 0; i < k_eff; ++i) {
                cta_top_c_vals[base_off + i] = sh_top_c_val[i];
                cta_top_c_idxs[base_off + i] = sh_top_c_idx[i];
                cta_top_lb_vals[base_off + i] = sh_top_lb_val[i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact Seed Threshold (merges Stage-1 CTAs + evaluates top-K seeds)
// ---------------------------------------------------------------------------

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_head_seed_threshold_kernel(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const float* __restrict__ cta_top_c_vals,
    const int32_t* __restrict__ cta_top_c_idxs,
    const float* __restrict__ cta_top_lb_vals,
    float* __restrict__ thresh_out,
    int32_t* __restrict__ seed_row0_out,
    int batch_m,
    int vocab_size,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int num_ctas,
    int k_eff) {
    constexpr int WORDS_PER_TILE = 8 * BITS;

    __shared__ ShLutStorage<LUT_MODE> lut_smem;
    __shared__ uint32_t sh_tile_u32[SCREEN_WARPS][WORDS_PER_TILE];
    __shared__ float sh_wval[SCREEN_WARPS];
    __shared__ int32_t sh_widx[SCREEN_WARPS];
    __shared__ int32_t sh_wsrc[SCREEN_WARPS];
    __shared__ int32_t sh_seed_idx[SCREEN_MAX_K];
    __shared__ float sh_seed_exact[SCREEN_MAX_K];
    __shared__ float sh_kth_lb;
    __shared__ int32_t sh_win_cta;

    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch_m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;

    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;
    const float w_code_scale = is_ih4
        ? ((510.0f / 127.0f) * lut0_val)
        : (max_abs / 127.0f);

    sh_init_trellis_lut<LUT_MODE>(
        lut_smem, lut_f32, trellis_depth, a0, a1, ih4_mult, is_ih4, inv_w, tid);
    if (tid < SCREEN_MAX_K) {
        sh_seed_idx[tid] = -1;
        sh_seed_exact[tid] = -1e30f;
    }
    __syncthreads();

    const int64_t cta_base = (static_cast<int64_t>(m_idx) * num_ctas + tid) * k_eff;

    // 1. K-way exact merge across Stage-1 CTAs to get top-K distinct coarse seed rows.
    int ptr_c = 0;
    float cur_cv = -1e30f;
    int32_t cur_ci = -1;
    if (tid < num_ctas && k_eff > 0) {
        cur_cv = cta_top_c_vals[cta_base];
        cur_ci = cta_top_c_idxs[cta_base];
    }
    for (int k = 0; k < k_eff; ++k) {
        float bv = cur_cv;
        int32_t bi = cur_ci;
        int32_t bs = tid;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            const int32_t os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (sh_cand_better(ov, oi, bv, bi)) {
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
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_cand_better(sh_wval[i], sh_widx[i], gv, gi)) {
                    gv = sh_wval[i];
                    gi = sh_widx[i];
                    gs = sh_wsrc[i];
                }
            }
            sh_seed_idx[k] = gi;
            sh_win_cta = (gi >= 0) ? gs : -1;
        }
        __syncthreads();
        if (tid == sh_win_cta) {
            ++ptr_c;
            if (ptr_c < k_eff) {
                cur_cv = cta_top_c_vals[cta_base + ptr_c];
                cur_ci = cta_top_c_idxs[cta_base + ptr_c];
            } else {
                cur_cv = -1e30f;
                cur_ci = -1;
            }
        }
    }

    // 2. K-way exact merge across Stage-1 CTAs to get exact global K-th largest lb.
    int ptr_lb = 0;
    float cur_lb = (tid < num_ctas && k_eff > 0) ? cta_top_lb_vals[cta_base] : -1e30f;
    for (int k = 0; k < k_eff; ++k) {
        float bv = cur_lb;
        int32_t bs = tid;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (ov > bv) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            sh_wval[w] = bv;
            sh_wsrc[w] = bs;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = sh_wval[0];
            int32_t gs = sh_wsrc[0];
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_wval[i] > gv) {
                    gv = sh_wval[i];
                    gs = sh_wsrc[i];
                }
            }
            if (k == k_eff - 1) {
                sh_kth_lb = gv;
            }
            sh_win_cta = gs;
        }
        __syncthreads();
        if (tid == sh_win_cta) {
            ++ptr_lb;
            cur_lb = (ptr_lb < k_eff) ? cta_top_lb_vals[cta_base + ptr_lb] : -1e30f;
        }
    }

    // 3. Evaluate exact trellis DP4A score on the K seed rows (4 warps in parallel).
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;
    const int8_t* x_row = x_i8 + static_cast<int64_t>(m_idx) * padded_in;
    const int64_t xsc_off = static_cast<int64_t>(m_idx) * n_groups;

    for (int j = w; j < k_eff; j += SCREEN_WARPS) {
        const int row_id = sh_seed_idx[j];
        if (row_id >= 0 && row_id < vocab_size) {
            const float sc = sh_eval_exact_trellis_row_dp4a<SUBSPACE_DIM, BITS, LUT_MODE>(
                row_id, x_row, x_scales, xsc_off, x_scales_fp16,
                packed_u32, tile_scales, w_scales_fp16, sh_tile_u32[w],
                n_groups, m_bits, u_mask, a0, a1, ih4_mult, is_ih4, inv_w, w_code_scale,
                lut_smem, lane);
            if (lane == 0) {
                sh_seed_exact[j] = sc;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float t_exact = 1e30f;
        int valid_cnt = 0;
        for (int j = 0; j < k_eff; ++j) {
            if (sh_seed_idx[j] >= 0) {
                if (sh_seed_exact[j] < t_exact) {
                    t_exact = sh_seed_exact[j];
                }
                ++valid_cnt;
            }
        }
        if (valid_cnt < k_eff) {
            t_exact = -1e30f;
        }
        thresh_out[m_idx] = fmaxf(sh_kth_lb, t_exact);
        seed_row0_out[m_idx] = (sh_seed_idx[0] >= 0) ? sh_seed_idx[0] : 0;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Warp-compacted Candidate Filter (ub >= thresh, sound under softcap)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
screened_head_filter_kernel(
    const float* __restrict__ row_ub,
    const float* __restrict__ thresh_in,
    int32_t* __restrict__ cand_rows,
    int32_t* __restrict__ cand_counts,
    int batch_m,
    int vocab_size,
    float softcap) {
    const int m_idx = static_cast<int>(blockIdx.y);
    if (m_idx >= batch_m) {
        return;
    }
    const float thresh = thresh_in[m_idx];
    const float th_eff = sh_apply_softcap(thresh, softcap);
    const float* ub_m = row_ub + static_cast<int64_t>(m_idx) * vocab_size;
    int32_t* cand_m = cand_rows + static_cast<int64_t>(m_idx) * vocab_size;
    int32_t* cnt_ptr = cand_counts + m_idx;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tid_global = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    const int v_aligned = (vocab_size + 31) & ~31;

    for (int r = tid_global; r < v_aligned; r += stride) {
        bool keep = false;
        if (r < vocab_size) {
            const float ub = ub_m[r];
            keep = (softcap > 0.0f)
                ? (sh_apply_softcap(ub, softcap) >= th_eff)
                : (ub >= thresh);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            int32_t base_pos = 0;
            if (lane == 0) {
                base_pos = atomicAdd(cnt_ptr, __popc(mask));
            }
            base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0);
            if (keep) {
                const int off = __popc(mask & ((1u << lane) - 1u));
                cand_m[base_pos + off] = r;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5 (Stage 2): Exact Trellis DP4A Refinement on Surviving Rows ONLY
// ---------------------------------------------------------------------------

template <int SUBSPACE_DIM, int BITS, int LUT_MODE>
__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_head_stage2_refine_kernel(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const int32_t* __restrict__ cand_rows,
    const int32_t* __restrict__ cand_counts,
    float* __restrict__ stage2_vals,
    int32_t* __restrict__ stage2_idxs,
    int batch_m,
    int vocab_size,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int k_eff,
    float softcap) {
    constexpr int WORDS_PER_TILE = 8 * BITS;

    __shared__ ShLutStorage<LUT_MODE> lut_smem;
    __shared__ uint32_t sh_tile_u32[SCREEN_WARPS][WORDS_PER_TILE];
    __shared__ float sh_top_val[SCREEN_MAX_K];
    __shared__ int32_t sh_top_idx[SCREEN_MAX_K];
    __shared__ float sh_cand_val[SCREEN_WARPS];
    __shared__ int32_t sh_cand_idx[SCREEN_WARPS];
    __shared__ float sh_min_val;
    __shared__ int32_t sh_min_idx;
    __shared__ int sh_min_pos;

    const int m_idx = static_cast<int>(blockIdx.y);
    if (m_idx >= batch_m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int cta_id = static_cast<int>(blockIdx.x);
    const int num_ctas = static_cast<int>(gridDim.x);

    const uint32_t ih4_mult = (a1 << 16) | a0;
    const float lut0_val = lut_f32[0];
    const bool is_ih4 = (lut0_val > 0.0f);
    const float max_abs = is_ih4 ? 510.0f : fmaxf(fabsf(lut0_val), 1e-6f);
    const float inv_w = 127.0f / max_abs;
    const float w_code_scale = is_ih4
        ? ((510.0f / 127.0f) * lut0_val)
        : (max_abs / 127.0f);

    sh_init_trellis_lut<LUT_MODE>(
        lut_smem, lut_f32, trellis_depth, a0, a1, ih4_mult, is_ih4, inv_w, tid);

    const bool top1_only = (k_eff <= 1);
    if (!top1_only) {
        if (tid < SCREEN_MAX_K) {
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

    const int n_cands = cand_counts[m_idx];
    const int32_t* cand_m = cand_rows + static_cast<int64_t>(m_idx) * vocab_size;
    const int8_t* x_row = x_i8 + static_cast<int64_t>(m_idx) * padded_in;
    const int n_groups = padded_in / SUBSPACE_DIM;
    const int64_t xsc_off = static_cast<int64_t>(m_idx) * n_groups;
    const int m_bits = trellis_depth - BITS;
    const uint32_t u_mask = (1u << trellis_depth) - 1u;

    float best_val = -1e30f;
    int32_t best_idx = -1;

    const int total_warps = num_ctas * SCREEN_WARPS;
    for (int idx_base = cta_id * SCREEN_WARPS; idx_base < n_cands; idx_base += total_warps) {
        const int idx = idx_base + w;
        const bool valid = (idx < n_cands);
        int32_t row_id = -1;
        float score = -1e30f;

        if (valid) {
            row_id = cand_m[idx];
            if (row_id >= 0 && row_id < vocab_size) {
                score = sh_eval_exact_trellis_row_dp4a<SUBSPACE_DIM, BITS, LUT_MODE>(
                    row_id, x_row, x_scales, xsc_off, x_scales_fp16,
                    packed_u32, tile_scales, w_scales_fp16, sh_tile_u32[w],
                    n_groups, m_bits, u_mask, a0, a1, ih4_mult, is_ih4, inv_w, w_code_scale,
                    lut_smem, lane);
                score = sh_apply_softcap(score, softcap);
            } else {
                row_id = -1;
            }
        }

        if (top1_only) {
            if (lane == 0 && row_id >= 0 && sh_cand_better(score, row_id, best_val, best_idx)) {
                best_val = score;
                best_idx = row_id;
            }
        } else {
            int beat = 0;
            if (lane == 0) {
                sh_cand_val[w] = (row_id >= 0) ? score : -1e30f;
                sh_cand_idx[w] = row_id;
                if (row_id >= 0 && sh_cand_better(score, row_id, sh_min_val, sh_min_idx)) {
                    beat = 1;
                }
            }
            if (__syncthreads_or(beat)) {
                if (tid == 0) {
                    for (int c = 0; c < SCREEN_WARPS; ++c) {
                        const float cv = sh_cand_val[c];
                        const int32_t ci = sh_cand_idx[c];
                        if (ci >= 0 && sh_cand_better(cv, ci, sh_min_val, sh_min_idx)) {
                            sh_top_val[sh_min_pos] = cv;
                            sh_top_idx[sh_min_pos] = ci;
                            int worst = 0;
                            float wv = sh_top_val[0];
                            int32_t wi = sh_top_idx[0];
                            for (int j = 1; j < k_eff; ++j) {
                                if (sh_cand_better(wv, wi, sh_top_val[j], sh_top_idx[j])) {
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

    if (top1_only) {
        if (lane == 0) {
            sh_cand_val[w] = best_val;
            sh_cand_idx[w] = best_idx;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_cand_val[0];
            int32_t bi = sh_cand_idx[0];
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_cand_better(sh_cand_val[i], sh_cand_idx[i], bv, bi)) {
                    bv = sh_cand_val[i];
                    bi = sh_cand_idx[i];
                }
            }
            const int64_t out_off = static_cast<int64_t>(m_idx) * num_ctas + cta_id;
            stage2_vals[out_off] = bv;
            stage2_idxs[out_off] = bi;
        }
    } else {
        if (tid == 0) {
            for (int i = 1; i < k_eff; ++i) {
                const float kv = sh_top_val[i];
                const int32_t ki = sh_top_idx[i];
                int j = i - 1;
                while (j >= 0 && sh_cand_better(kv, ki, sh_top_val[j], sh_top_idx[j])) {
                    sh_top_val[j + 1] = sh_top_val[j];
                    sh_top_idx[j + 1] = sh_top_idx[j];
                    --j;
                }
                sh_top_val[j + 1] = kv;
                sh_top_idx[j + 1] = ki;
            }
            const int64_t base_off =
                (static_cast<int64_t>(m_idx) * num_ctas + cta_id) * k_eff;
            for (int i = 0; i < k_eff; ++i) {
                stage2_vals[base_off + i] = sh_top_val[i];
                stage2_idxs[base_off + i] = sh_top_idx[i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Final Top-K / Argmax Merge + Optional Fused step_advance
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_head_final_merge_kernel(
    const float* __restrict__ stage2_vals,
    const int32_t* __restrict__ stage2_idxs,
    const int32_t* __restrict__ seed_row0_in,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_idxs,
    int64_t* __restrict__ token_id_ptr,
    int64_t* __restrict__ pos_ptr,
    int64_t* __restrict__ seq_len_ptr,
    int64_t max_seq_len,
    int batch_m,
    int num_ctas,
    int k_eff) {
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch_m) {
        return;
    }

    __shared__ float sh_wval[SCREEN_WARPS];
    __shared__ int32_t sh_widx[SCREEN_WARPS];
    __shared__ int32_t sh_wsrc[SCREEN_WARPS];
    __shared__ int32_t sh_win_cta;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;

    const int64_t cta_base = (static_cast<int64_t>(m_idx) * num_ctas + tid) * k_eff;
    int ptr = 0;
    float cur_v = -1e30f;
    int32_t cur_i = -1;
    if (tid < num_ctas && k_eff > 0) {
        cur_v = stage2_vals[cta_base];
        cur_i = stage2_idxs[cta_base];
    }

    for (int k = 0; k < k_eff; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        int32_t bs = tid;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            const int32_t os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (sh_cand_better(ov, oi, bv, bi)) {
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
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_cand_better(sh_wval[i], sh_widx[i], gv, gi)) {
                    gv = sh_wval[i];
                    gi = sh_widx[i];
                    gs = sh_wsrc[i];
                }
            }
            if (gi < 0 && k == 0) {
                gi = seed_row0_in[m_idx];
            }
            const int64_t out_off = static_cast<int64_t>(m_idx) * k_eff + k;
            if (out_vals != nullptr) {
                out_vals[out_off] = gv;
            }
            out_idxs[out_off] = static_cast<int64_t>(gi >= 0 ? gi : 0);
            sh_win_cta = (gi >= 0) ? gs : -1;

            if (k == 0 && m_idx == 0) {
                const int64_t tok = static_cast<int64_t>(gi >= 0 ? gi : 0);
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
        }
        __syncthreads();
        if (tid == sh_win_cta) {
            ++ptr;
            if (ptr < k_eff) {
                cur_v = stage2_vals[cta_base + ptr];
                cur_i = stage2_idxs[cta_base + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = -1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------

template <int SUBSPACE_DIM, int BITS, int COARSE_BITS>
static void dispatch_build_index_lut(
    dim3 grid,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    uint8_t* coarse_packed,
    __half* coarse_scales,
    __half* err_norms,
    int vocab_size,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool w_scales_fp16,
    cudaStream_t stream) {
    if (trellis_depth <= 10) {
        screened_head_build_index_kernel<SUBSPACE_DIM, BITS, 0, COARSE_BITS>
            <<<grid, SCREEN_THREADS, 0, stream>>>(
                packed_u32, tile_scales, lut_f32, coarse_packed, coarse_scales, err_norms,
                vocab_size, padded_in, trellis_depth, a0, a1, w_scales_fp16);
    } else {
        screened_head_build_index_kernel<SUBSPACE_DIM, BITS, 2, COARSE_BITS>
            <<<grid, SCREEN_THREADS, 0, stream>>>(
                packed_u32, tile_scales, lut_f32, coarse_packed, coarse_scales, err_norms,
                vocab_size, padded_in, trellis_depth, a0, a1, w_scales_fp16);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SUBSPACE_DIM, int COARSE_BITS>
static void dispatch_build_index_bits(
    dim3 grid,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    uint8_t* coarse_packed,
    __half* coarse_scales,
    __half* err_norms,
    int vocab_size,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool w_scales_fp16,
    cudaStream_t stream) {
    switch (bits) {
        case 1:
            dispatch_build_index_lut<SUBSPACE_DIM, 1, COARSE_BITS>(
                grid, packed_u32, tile_scales, lut_f32, coarse_packed, coarse_scales, err_norms,
                vocab_size, padded_in, trellis_depth, a0, a1, w_scales_fp16, stream);
            break;
        case 2:
            dispatch_build_index_lut<SUBSPACE_DIM, 2, COARSE_BITS>(
                grid, packed_u32, tile_scales, lut_f32, coarse_packed, coarse_scales, err_norms,
                vocab_size, padded_in, trellis_depth, a0, a1, w_scales_fp16, stream);
            break;
        case 3:
            dispatch_build_index_lut<SUBSPACE_DIM, 3, COARSE_BITS>(
                grid, packed_u32, tile_scales, lut_f32, coarse_packed, coarse_scales, err_norms,
                vocab_size, padded_in, trellis_depth, a0, a1, w_scales_fp16, stream);
            break;
        case 4:
            dispatch_build_index_lut<SUBSPACE_DIM, 4, COARSE_BITS>(
                grid, packed_u32, tile_scales, lut_f32, coarse_packed, coarse_scales, err_norms,
                vocab_size, padded_in, trellis_depth, a0, a1, w_scales_fp16, stream);
            break;
        case 5:
            dispatch_build_index_lut<SUBSPACE_DIM, 5, COARSE_BITS>(
                grid, packed_u32, tile_scales, lut_f32, coarse_packed, coarse_scales, err_norms,
                vocab_size, padded_in, trellis_depth, a0, a1, w_scales_fp16, stream);
            break;
        case 6:
            dispatch_build_index_lut<SUBSPACE_DIM, 6, COARSE_BITS>(
                grid, packed_u32, tile_scales, lut_f32, coarse_packed, coarse_scales, err_norms,
                vocab_size, padded_in, trellis_depth, a0, a1, w_scales_fp16, stream);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
}

template <int SUBSPACE_DIM, int BITS>
static void dispatch_seed_and_stage2_lut(
    const int8_t* x_i8,
    const void* x_scales,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const float* cta_top_c_vals,
    const int32_t* cta_top_c_idxs,
    const float* cta_top_lb_vals,
    const float* row_ub,
    float* thresh_buf,
    int32_t* seed_row0_buf,
    int32_t* cand_rows,
    int32_t* cand_counts,
    float* stage2_vals,
    int32_t* stage2_idxs,
    int batch_m,
    int vocab_size,
    int padded_in,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int num_ctas_s1,
    int num_ctas_s2,
    int k_eff,
    float softcap,
    cudaStream_t stream) {
    const dim3 grid_seed(static_cast<unsigned int>(batch_m), 1u, 1u);
    const int filter_blocks = (vocab_size + 255) / 256;
    const dim3 grid_filter(
        static_cast<unsigned int>(filter_blocks > 256 ? 256 : (filter_blocks < 1 ? 1 : filter_blocks)),
        static_cast<unsigned int>(batch_m),
        1u);
    const dim3 grid_s2(
        static_cast<unsigned int>(num_ctas_s2),
        static_cast<unsigned int>(batch_m),
        1u);

    if (trellis_depth <= 10) {
        screened_head_seed_threshold_kernel<SUBSPACE_DIM, BITS, 0>
            <<<grid_seed, SCREEN_THREADS, 0, stream>>>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cta_top_c_vals, cta_top_c_idxs, cta_top_lb_vals,
                thresh_buf, seed_row0_buf, batch_m, vocab_size, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16, num_ctas_s1, k_eff);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        screened_head_filter_kernel<<<grid_filter, 256, 0, stream>>>(
            row_ub, thresh_buf, cand_rows, cand_counts, batch_m, vocab_size, softcap);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        screened_head_stage2_refine_kernel<SUBSPACE_DIM, BITS, 0>
            <<<grid_s2, SCREEN_THREADS, 0, stream>>>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cand_rows, cand_counts, stage2_vals, stage2_idxs,
                batch_m, vocab_size, padded_in, trellis_depth,
                a0, a1, x_scales_fp16, w_scales_fp16, k_eff, softcap);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        screened_head_seed_threshold_kernel<SUBSPACE_DIM, BITS, 2>
            <<<grid_seed, SCREEN_THREADS, 0, stream>>>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cta_top_c_vals, cta_top_c_idxs, cta_top_lb_vals,
                thresh_buf, seed_row0_buf, batch_m, vocab_size, padded_in,
                trellis_depth, a0, a1, x_scales_fp16, w_scales_fp16, num_ctas_s1, k_eff);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        screened_head_filter_kernel<<<grid_filter, 256, 0, stream>>>(
            row_ub, thresh_buf, cand_rows, cand_counts, batch_m, vocab_size, softcap);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        screened_head_stage2_refine_kernel<SUBSPACE_DIM, BITS, 2>
            <<<grid_s2, SCREEN_THREADS, 0, stream>>>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cand_rows, cand_counts, stage2_vals, stage2_idxs,
                batch_m, vocab_size, padded_in, trellis_depth,
                a0, a1, x_scales_fp16, w_scales_fp16, k_eff, softcap);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template <int SUBSPACE_DIM>
static void dispatch_seed_and_stage2_bits(
    const int8_t* x_i8,
    const void* x_scales,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const float* cta_top_c_vals,
    const int32_t* cta_top_c_idxs,
    const float* cta_top_lb_vals,
    const float* row_ub,
    float* thresh_buf,
    int32_t* seed_row0_buf,
    int32_t* cand_rows,
    int32_t* cand_counts,
    float* stage2_vals,
    int32_t* stage2_idxs,
    int batch_m,
    int vocab_size,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t a0,
    uint32_t a1,
    bool x_scales_fp16,
    bool w_scales_fp16,
    int num_ctas_s1,
    int num_ctas_s2,
    int k_eff,
    float softcap,
    cudaStream_t stream) {
    switch (bits) {
        case 1:
            dispatch_seed_and_stage2_lut<SUBSPACE_DIM, 1>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cta_top_c_vals, cta_top_c_idxs, cta_top_lb_vals, row_ub,
                thresh_buf, seed_row0_buf, cand_rows, cand_counts, stage2_vals, stage2_idxs,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_ctas_s1, num_ctas_s2, k_eff, softcap, stream);
            break;
        case 2:
            dispatch_seed_and_stage2_lut<SUBSPACE_DIM, 2>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cta_top_c_vals, cta_top_c_idxs, cta_top_lb_vals, row_ub,
                thresh_buf, seed_row0_buf, cand_rows, cand_counts, stage2_vals, stage2_idxs,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_ctas_s1, num_ctas_s2, k_eff, softcap, stream);
            break;
        case 3:
            dispatch_seed_and_stage2_lut<SUBSPACE_DIM, 3>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cta_top_c_vals, cta_top_c_idxs, cta_top_lb_vals, row_ub,
                thresh_buf, seed_row0_buf, cand_rows, cand_counts, stage2_vals, stage2_idxs,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_ctas_s1, num_ctas_s2, k_eff, softcap, stream);
            break;
        case 4:
            dispatch_seed_and_stage2_lut<SUBSPACE_DIM, 4>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cta_top_c_vals, cta_top_c_idxs, cta_top_lb_vals, row_ub,
                thresh_buf, seed_row0_buf, cand_rows, cand_counts, stage2_vals, stage2_idxs,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_ctas_s1, num_ctas_s2, k_eff, softcap, stream);
            break;
        case 5:
            dispatch_seed_and_stage2_lut<SUBSPACE_DIM, 5>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cta_top_c_vals, cta_top_c_idxs, cta_top_lb_vals, row_ub,
                thresh_buf, seed_row0_buf, cand_rows, cand_counts, stage2_vals, stage2_idxs,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_ctas_s1, num_ctas_s2, k_eff, softcap, stream);
            break;
        case 6:
            dispatch_seed_and_stage2_lut<SUBSPACE_DIM, 6>(
                x_i8, x_scales, packed_u32, tile_scales, lut_f32,
                cta_top_c_vals, cta_top_c_idxs, cta_top_lb_vals, row_ub,
                thresh_buf, seed_row0_buf, cand_rows, cand_counts, stage2_vals, stage2_idxs,
                batch_m, vocab_size, padded_in, trellis_depth, a0, a1,
                x_scales_fp16, w_scales_fp16, num_ctas_s1, num_ctas_s2, k_eff, softcap, stream);
            break;
        default:
            TORCH_CHECK(false, "bits must be in [1, 6]");
    }
}

static void launch_screened_head_pipeline(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    torch::Tensor coarse_packed,
    torch::Tensor coarse_scales,
    torch::Tensor err_norms,
    int64_t vocab_size,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t k_req,
    int64_t subspace_dim,
    int64_t coarse_bits,
    double final_logit_softcapping,
    float* out_vals_ptr,
    int64_t* out_idxs_ptr,
    int32_t* cand_counts_ptr,
    int64_t* token_id_ptr,
    int64_t* pos_ptr,
    int64_t* seq_len_ptr,
    int64_t max_seq_len) {
    TORCH_CHECK(x_i8.is_cuda() && x_scales.is_cuda() && packed_u32.is_cuda() &&
                tile_scales.is_cuda() && lut_f32.is_cuda() &&
                coarse_packed.is_cuda() && coarse_scales.is_cuda() && err_norms.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(x_i8.scalar_type() == torch::kChar, "x_i8 must be int8");
    const bool x_scales_fp16 = (x_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(x_scales_fp16 || x_scales.scalar_type() == torch::kFloat32,
                "x_scales must be float32 or float16");
    const bool w_scales_fp16 = (tile_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(w_scales_fp16 || tile_scales.scalar_type() == torch::kFloat32,
                "tile_scales must be float32 or float16");
    TORCH_CHECK(lut_f32.scalar_type() == torch::kFloat32, "lut_f32 must be float32");
    TORCH_CHECK(coarse_packed.scalar_type() == torch::kByte, "coarse_packed must be uint8");
    TORCH_CHECK(coarse_scales.scalar_type() == torch::kFloat16, "coarse_scales must be float16");
    TORCH_CHECK(err_norms.scalar_type() == torch::kFloat16, "err_norms must be float16");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(coarse_bits == 1 || coarse_bits == 2, "coarse_bits must be 1 or 2");
    TORCH_CHECK(padded_in > 0 && (padded_in % subspace_dim == 0),
                "padded_in must be positive and divisible by subspace_dim");
    TORCH_CHECK(vocab_size > 0, "vocab_size must be positive");
    TORCH_CHECK(bits >= 1 && bits <= 6, "bits must be in [1, 6]");
    TORCH_CHECK(trellis_depth >= 8 && trellis_depth <= 16, "trellis_depth must be in [8, 16]");
    TORCH_CHECK(k_req >= 1 && k_req <= SCREEN_MAX_K, "k must be in [1, 64]");

    auto xi_c = x_i8.contiguous();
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
    auto cp_c = coarse_packed.contiguous();
    if ((reinterpret_cast<uintptr_t>(cp_c.data_ptr()) & 15u) != 0u) {
        cp_c = cp_c.clone();
    }
    auto cs_c = coarse_scales.contiguous();
    auto en_c = err_norms.contiguous();

    const int64_t batch_m = xi_c.numel() / padded_in;
    if (batch_m == 0) {
        return;
    }

    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t total_blocks = (vocab_size + tile_rows - 1) / tile_rows;
    const int64_t expected_trellis_bytes = total_blocks * n_groups * ((256 * bits) / 8);
    const int64_t expected_coarse_bytes = vocab_size * ((padded_in * coarse_bits) / 8);
    TORCH_CHECK(static_cast<int64_t>(pk_c.nbytes()) >= expected_trellis_bytes,
                "packed_u32 buffer too small");
    TORCH_CHECK(static_cast<int64_t>(cp_c.nbytes()) >= expected_coarse_bytes,
                "coarse_packed buffer too small");
    TORCH_CHECK(cs_c.numel() >= vocab_size * n_groups, "coarse_scales buffer too small");
    TORCH_CHECK(en_c.numel() >= vocab_size * n_groups, "err_norms buffer too small");
    TORCH_CHECK(xs_c.numel() >= batch_m * n_groups, "x_scales buffer too small");
    TORCH_CHECK(ts_c.numel() >= total_blocks * n_groups, "tile_scales buffer too small");

    const int k_eff = static_cast<int>(k_req < vocab_size ? k_req : vocab_size);
    const cudaDeviceProp* dev_prop = at::cuda::getCurrentDeviceProperties();
    const int sm_count = (dev_prop->multiProcessorCount > 0) ? dev_prop->multiProcessorCount : 58;
    int num_ctas_s1 = sm_count;
    const int max_useful = static_cast<int>((vocab_size + SCREEN_WARPS - 1) / SCREEN_WARPS);
    if (num_ctas_s1 > max_useful) num_ctas_s1 = max_useful;
    if (num_ctas_s1 > SCREEN_MAX_CTAS) num_ctas_s1 = SCREEN_MAX_CTAS;
    if (num_ctas_s1 < 1) num_ctas_s1 = 1;
    const int num_ctas_s2 = num_ctas_s1;

    auto opts_f32 = xi_c.options().dtype(torch::kFloat32);
    auto opts_i32 = xi_c.options().dtype(torch::kInt32);
    auto x_norms_buf = torch::empty({batch_m, n_groups}, opts_f32);
    auto row_ub_buf = torch::empty({batch_m, vocab_size}, opts_f32);
    auto cta_top_c_vals = torch::empty({batch_m, num_ctas_s1, k_eff}, opts_f32);
    auto cta_top_c_idxs = torch::empty({batch_m, num_ctas_s1, k_eff}, opts_i32);
    auto cta_top_lb_vals = torch::empty({batch_m, num_ctas_s1, k_eff}, opts_f32);
    auto thresh_buf = torch::empty({batch_m}, opts_f32);
    auto seed_row0_buf = torch::empty({batch_m}, opts_i32);
    auto cand_rows_buf = torch::empty({batch_m, vocab_size}, opts_i32);
    auto stage2_vals_buf = torch::empty({batch_m, num_ctas_s2, k_eff}, opts_f32);
    auto stage2_idxs_buf = torch::empty({batch_m, num_ctas_s2, k_eff}, opts_i32);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const uint32_t* pk_ptr = reinterpret_cast<const uint32_t*>(pk_c.data_ptr());
    const float softcap = static_cast<float>(final_logit_softcapping);

    const dim3 grid_init(static_cast<unsigned int>(batch_m), 1u, 1u);
    const dim3 grid_s1(
        static_cast<unsigned int>(num_ctas_s1),
        static_cast<unsigned int>(batch_m),
        1u);

    if (subspace_dim == 128) {
        screened_head_x_norms_init_kernel<128><<<grid_init, SCREEN_THREADS, 0, stream>>>(
            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_scales_fp16,
            x_norms_buf.data_ptr<float>(), cand_counts_ptr,
            static_cast<int>(batch_m), static_cast<int>(padded_in));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (coarse_bits == 2) {
            screened_head_stage1_coarse_kernel<128, 2><<<grid_s1, SCREEN_THREADS, 0, stream>>>(
                xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_norms_buf.data_ptr<float>(),
                cp_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(cs_c.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(en_c.data_ptr<at::Half>()),
                row_ub_buf.data_ptr<float>(),
                cta_top_c_vals.data_ptr<float>(), cta_top_c_idxs.data_ptr<int32_t>(),
                cta_top_lb_vals.data_ptr<float>(),
                static_cast<int>(batch_m), static_cast<int>(vocab_size),
                static_cast<int>(padded_in), x_scales_fp16, k_eff);
        } else {
            screened_head_stage1_coarse_kernel<128, 1><<<grid_s1, SCREEN_THREADS, 0, stream>>>(
                xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_norms_buf.data_ptr<float>(),
                cp_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(cs_c.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(en_c.data_ptr<at::Half>()),
                row_ub_buf.data_ptr<float>(),
                cta_top_c_vals.data_ptr<float>(), cta_top_c_idxs.data_ptr<int32_t>(),
                cta_top_lb_vals.data_ptr<float>(),
                static_cast<int>(batch_m), static_cast<int>(vocab_size),
                static_cast<int>(padded_in), x_scales_fp16, k_eff);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dispatch_seed_and_stage2_bits<128>(
            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), pk_ptr, ts_c.data_ptr(),
            lut_c.data_ptr<float>(), cta_top_c_vals.data_ptr<float>(),
            cta_top_c_idxs.data_ptr<int32_t>(), cta_top_lb_vals.data_ptr<float>(),
            row_ub_buf.data_ptr<float>(), thresh_buf.data_ptr<float>(),
            seed_row0_buf.data_ptr<int32_t>(), cand_rows_buf.data_ptr<int32_t>(),
            cand_counts_ptr, stage2_vals_buf.data_ptr<float>(),
            stage2_idxs_buf.data_ptr<int32_t>(),
            static_cast<int>(batch_m), static_cast<int>(vocab_size),
            static_cast<int>(padded_in), static_cast<int>(bits),
            static_cast<int>(trellis_depth), a0_u32, a1_u32,
            x_scales_fp16, w_scales_fp16, num_ctas_s1, num_ctas_s2, k_eff, softcap, stream);
    } else {
        screened_head_x_norms_init_kernel<64><<<grid_init, SCREEN_THREADS, 0, stream>>>(
            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_scales_fp16,
            x_norms_buf.data_ptr<float>(), cand_counts_ptr,
            static_cast<int>(batch_m), static_cast<int>(padded_in));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (coarse_bits == 2) {
            screened_head_stage1_coarse_kernel<64, 2><<<grid_s1, SCREEN_THREADS, 0, stream>>>(
                xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_norms_buf.data_ptr<float>(),
                cp_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(cs_c.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(en_c.data_ptr<at::Half>()),
                row_ub_buf.data_ptr<float>(),
                cta_top_c_vals.data_ptr<float>(), cta_top_c_idxs.data_ptr<int32_t>(),
                cta_top_lb_vals.data_ptr<float>(),
                static_cast<int>(batch_m), static_cast<int>(vocab_size),
                static_cast<int>(padded_in), x_scales_fp16, k_eff);
        } else {
            screened_head_stage1_coarse_kernel<64, 1><<<grid_s1, SCREEN_THREADS, 0, stream>>>(
                xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_norms_buf.data_ptr<float>(),
                cp_c.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(cs_c.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(en_c.data_ptr<at::Half>()),
                row_ub_buf.data_ptr<float>(),
                cta_top_c_vals.data_ptr<float>(), cta_top_c_idxs.data_ptr<int32_t>(),
                cta_top_lb_vals.data_ptr<float>(),
                static_cast<int>(batch_m), static_cast<int>(vocab_size),
                static_cast<int>(padded_in), x_scales_fp16, k_eff);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dispatch_seed_and_stage2_bits<64>(
            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), pk_ptr, ts_c.data_ptr(),
            lut_c.data_ptr<float>(), cta_top_c_vals.data_ptr<float>(),
            cta_top_c_idxs.data_ptr<int32_t>(), cta_top_lb_vals.data_ptr<float>(),
            row_ub_buf.data_ptr<float>(), thresh_buf.data_ptr<float>(),
            seed_row0_buf.data_ptr<int32_t>(), cand_rows_buf.data_ptr<int32_t>(),
            cand_counts_ptr, stage2_vals_buf.data_ptr<float>(),
            stage2_idxs_buf.data_ptr<int32_t>(),
            static_cast<int>(batch_m), static_cast<int>(vocab_size),
            static_cast<int>(padded_in), static_cast<int>(bits),
            static_cast<int>(trellis_depth), a0_u32, a1_u32,
            x_scales_fp16, w_scales_fp16, num_ctas_s1, num_ctas_s2, k_eff, softcap, stream);
    }

    screened_head_final_merge_kernel<<<static_cast<unsigned int>(batch_m), SCREEN_THREADS, 0, stream>>>(
        stage2_vals_buf.data_ptr<float>(),
        stage2_idxs_buf.data_ptr<int32_t>(),
        seed_row0_buf.data_ptr<int32_t>(),
        out_vals_ptr,
        out_idxs_ptr,
        token_id_ptr,
        pos_ptr,
        seq_len_ptr,
        max_seq_len,
        static_cast<int>(batch_m),
        num_ctas_s2,
        k_eff);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// Public C++ entrypoints
// ---------------------------------------------------------------------------

std::vector<torch::Tensor> mate_cuda_build_screened_head_index(
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    int64_t vocab_size,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t subspace_dim,
    int64_t coarse_bits) {
    TORCH_CHECK(packed_u32.is_cuda() && tile_scales.is_cuda() && lut_f32.is_cuda(),
                "inputs must be CUDA tensors");
    const bool w_scales_fp16 = (tile_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(w_scales_fp16 || tile_scales.scalar_type() == torch::kFloat32,
                "tile_scales must be float32 or float16");
    TORCH_CHECK(lut_f32.scalar_type() == torch::kFloat32, "lut_f32 must be float32");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128, "subspace_dim must be 64 or 128");
    TORCH_CHECK(coarse_bits == 1 || coarse_bits == 2, "coarse_bits must be 1 or 2");
    TORCH_CHECK(padded_in > 0 && (padded_in % subspace_dim == 0),
                "padded_in must be positive and divisible by subspace_dim");
    TORCH_CHECK(vocab_size > 0, "vocab_size must be positive");
    TORCH_CHECK(bits >= 1 && bits <= 6, "bits must be in [1, 6]");
    TORCH_CHECK(trellis_depth >= 8 && trellis_depth <= 16, "trellis_depth must be in [8, 16]");

    c10::cuda::CUDAGuard device_guard(packed_u32.device());
    auto pk_c = packed_u32.contiguous();
    if ((reinterpret_cast<uintptr_t>(pk_c.data_ptr()) & 15u) != 0u) {
        pk_c = pk_c.clone();
    }
    auto ts_c = tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();

    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t row_bytes = (padded_in * coarse_bits) / 8;
    auto coarse_packed = torch::empty(
        {vocab_size, row_bytes}, pk_c.options().dtype(torch::kByte));
    auto coarse_scales = torch::empty(
        {vocab_size, n_groups}, pk_c.options().dtype(torch::kFloat16));
    auto err_norms = torch::empty(
        {vocab_size, n_groups}, pk_c.options().dtype(torch::kFloat16));

    const dim3 grid(static_cast<unsigned int>((vocab_size + SCREEN_WARPS - 1) / SCREEN_WARPS), 1u, 1u);
    const uint32_t a0_u32 = static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t a1_u32 = static_cast<uint32_t>(a1 & 0xFFFF);
    const uint32_t* pk_ptr = reinterpret_cast<const uint32_t*>(pk_c.data_ptr());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (subspace_dim == 128) {
        if (coarse_bits == 2) {
            dispatch_build_index_bits<128, 2>(
                grid, pk_ptr, ts_c.data_ptr(), lut_c.data_ptr<float>(),
                coarse_packed.data_ptr<uint8_t>(),
                reinterpret_cast<__half*>(coarse_scales.data_ptr<at::Half>()),
                reinterpret_cast<__half*>(err_norms.data_ptr<at::Half>()),
                static_cast<int>(vocab_size), static_cast<int>(padded_in),
                static_cast<int>(bits), static_cast<int>(trellis_depth),
                a0_u32, a1_u32, w_scales_fp16, stream);
        } else {
            dispatch_build_index_bits<128, 1>(
                grid, pk_ptr, ts_c.data_ptr(), lut_c.data_ptr<float>(),
                coarse_packed.data_ptr<uint8_t>(),
                reinterpret_cast<__half*>(coarse_scales.data_ptr<at::Half>()),
                reinterpret_cast<__half*>(err_norms.data_ptr<at::Half>()),
                static_cast<int>(vocab_size), static_cast<int>(padded_in),
                static_cast<int>(bits), static_cast<int>(trellis_depth),
                a0_u32, a1_u32, w_scales_fp16, stream);
        }
    } else {
        if (coarse_bits == 2) {
            dispatch_build_index_bits<64, 2>(
                grid, pk_ptr, ts_c.data_ptr(), lut_c.data_ptr<float>(),
                coarse_packed.data_ptr<uint8_t>(),
                reinterpret_cast<__half*>(coarse_scales.data_ptr<at::Half>()),
                reinterpret_cast<__half*>(err_norms.data_ptr<at::Half>()),
                static_cast<int>(vocab_size), static_cast<int>(padded_in),
                static_cast<int>(bits), static_cast<int>(trellis_depth),
                a0_u32, a1_u32, w_scales_fp16, stream);
        } else {
            dispatch_build_index_bits<64, 1>(
                grid, pk_ptr, ts_c.data_ptr(), lut_c.data_ptr<float>(),
                coarse_packed.data_ptr<uint8_t>(),
                reinterpret_cast<__half*>(coarse_scales.data_ptr<at::Half>()),
                reinterpret_cast<__half*>(err_norms.data_ptr<at::Half>()),
                static_cast<int>(vocab_size), static_cast<int>(padded_in),
                static_cast<int>(bits), static_cast<int>(trellis_depth),
                a0_u32, a1_u32, w_scales_fp16, stream);
        }
    }

    return {coarse_packed, coarse_scales, err_norms};
}

torch::Tensor mate_cuda_screened_head_argmax_i8(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    torch::Tensor coarse_packed,
    torch::Tensor coarse_scales,
    torch::Tensor err_norms,
    int64_t vocab_size,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t subspace_dim,
    int64_t coarse_bits,
    double final_logit_softcapping,
    c10::optional<torch::Tensor> next_token_out,
    c10::optional<torch::Tensor> token_id_opt,
    c10::optional<torch::Tensor> pos_opt,
    c10::optional<torch::Tensor> seq_len_opt,
    int64_t max_seq_len,
    c10::optional<torch::Tensor> cand_counts_out) {
    c10::cuda::CUDAGuard device_guard(x_i8.device());
    const int64_t batch_m = x_i8.numel() / padded_in;

    torch::Tensor out_tok;
    if (next_token_out.has_value() && next_token_out.value().defined() &&
        next_token_out.value().numel() > 0) {
        out_tok = next_token_out.value();
        TORCH_CHECK(out_tok.is_cuda() && out_tok.scalar_type() == torch::kInt64 &&
                    out_tok.is_contiguous() && out_tok.numel() >= batch_m,
                    "next_token_out must be contiguous CUDA int64 tensor with >= M elements");
    } else {
        out_tok = torch::empty({batch_m}, x_i8.options().dtype(torch::kInt64));
    }

    torch::Tensor cand_counts;
    if (cand_counts_out.has_value() && cand_counts_out.value().defined() &&
        cand_counts_out.value().numel() > 0) {
        cand_counts = cand_counts_out.value();
        TORCH_CHECK(cand_counts.is_cuda() && cand_counts.scalar_type() == torch::kInt32 &&
                    cand_counts.is_contiguous() && cand_counts.numel() >= batch_m,
                    "cand_counts_out must be contiguous CUDA int32 tensor with >= M elements");
    } else {
        cand_counts = torch::empty({batch_m}, x_i8.options().dtype(torch::kInt32));
    }

    int64_t* token_id_ptr = nullptr;
    if (token_id_opt.has_value() && token_id_opt.value().defined() &&
        token_id_opt.value().numel() > 0) {
        TORCH_CHECK(token_id_opt.value().is_cuda() &&
                    token_id_opt.value().scalar_type() == torch::kInt64,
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
    if (seq_len_opt.has_value() && seq_len_opt.value().defined() &&
        seq_len_opt.value().numel() > 0) {
        TORCH_CHECK(seq_len_opt.value().is_cuda() &&
                    seq_len_opt.value().scalar_type() == torch::kInt64,
                    "seq_len must be CUDA int64");
        seq_len_ptr = seq_len_opt.value().data_ptr<int64_t>();
    }

    launch_screened_head_pipeline(
        x_i8, x_scales, packed_u32, tile_scales, lut_f32,
        coarse_packed, coarse_scales, err_norms,
        vocab_size, padded_in, bits, trellis_depth, a0, a1,
        1, subspace_dim, coarse_bits, final_logit_softcapping,
        nullptr, out_tok.data_ptr<int64_t>(), cand_counts.data_ptr<int32_t>(),
        token_id_ptr, pos_ptr, seq_len_ptr, max_seq_len);
    return out_tok;
}

std::vector<torch::Tensor> mate_cuda_screened_head_topk_i8(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
    torch::Tensor packed_u32,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    torch::Tensor coarse_packed,
    torch::Tensor coarse_scales,
    torch::Tensor err_norms,
    int64_t vocab_size,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t k,
    int64_t subspace_dim,
    int64_t coarse_bits,
    double final_logit_softcapping) {
    c10::cuda::CUDAGuard device_guard(x_i8.device());
    const int64_t batch_m = x_i8.numel() / padded_in;
    const int64_t k_eff = (k < vocab_size) ? k : vocab_size;

    auto top_vals = torch::empty({batch_m, k_eff}, x_i8.options().dtype(torch::kFloat32));
    auto top_idxs = torch::empty({batch_m, k_eff}, x_i8.options().dtype(torch::kInt64));
    auto cand_counts = torch::empty({batch_m}, x_i8.options().dtype(torch::kInt32));

    launch_screened_head_pipeline(
        x_i8, x_scales, packed_u32, tile_scales, lut_f32,
        coarse_packed, coarse_scales, err_norms,
        vocab_size, padded_in, bits, trellis_depth, a0, a1,
        k_eff, subspace_dim, coarse_bits, final_logit_softcapping,
        top_vals.data_ptr<float>(), top_idxs.data_ptr<int64_t>(),
        cand_counts.data_ptr<int32_t>(), nullptr, nullptr, nullptr, 0);
    return {top_vals, top_idxs, cand_counts};
}

// ---------------------------------------------------------------------------
// S3: Bit-Exact Two-Stage Cauchy-Schwarz Screened BF16 LM-Head Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ float2 sh_bf16x2_to_f2(uint32_t u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
#else
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
    return make_float2(__bfloat162float(p[0]), __bfloat162float(p[1]));
#endif
}

__device__ __forceinline__ float sh_ldg_bias_opt(
    const void* __restrict__ ptr, int64_t idx, int bias_dtype) {
    if (bias_dtype == 1) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    if (bias_dtype == 2) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    if (bias_dtype == 3) {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    return 0.0f;
}

__device__ __forceinline__ float sh_q2_dot_bf16x8(uint32_t q16, uint4 xv) {
    float acc = 0.0f;
    const float2 x0 = sh_bf16x2_to_f2(xv.x);
    acc = fmaf(fmaf(static_cast<float>(q16 & 3u), 2.0f, -3.0f), x0.x, acc);
    acc = fmaf(fmaf(static_cast<float>((q16 >> 2) & 3u), 2.0f, -3.0f), x0.y, acc);
    const float2 x1 = sh_bf16x2_to_f2(xv.y);
    acc = fmaf(fmaf(static_cast<float>((q16 >> 4) & 3u), 2.0f, -3.0f), x1.x, acc);
    acc = fmaf(fmaf(static_cast<float>((q16 >> 6) & 3u), 2.0f, -3.0f), x1.y, acc);
    const float2 x2 = sh_bf16x2_to_f2(xv.z);
    acc = fmaf(fmaf(static_cast<float>((q16 >> 8) & 3u), 2.0f, -3.0f), x2.x, acc);
    acc = fmaf(fmaf(static_cast<float>((q16 >> 10) & 3u), 2.0f, -3.0f), x2.y, acc);
    const float2 x3 = sh_bf16x2_to_f2(xv.w);
    acc = fmaf(fmaf(static_cast<float>((q16 >> 12) & 3u), 2.0f, -3.0f), x3.x, acc);
    acc = fmaf(fmaf(static_cast<float>((q16 >> 14) & 3u), 2.0f, -3.0f), x3.y, acc);
    return acc;
}

__device__ __forceinline__ float sh_eval_exact_bf16_row(
    int row_id,
    const __nv_bfloat16* __restrict__ x_row,
    const __nv_bfloat16* __restrict__ w_bf16,
    const void* __restrict__ bias_ptr,
    int bias_dtype,
    int hidden_k,
    int lane) {
    const __nv_bfloat16* w_row = w_bf16 + static_cast<int64_t>(row_id) * hidden_k;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    const int n_vec8 = hidden_k >> 3;
    float acc = 0.0f;
    for (int v = lane; v < n_vec8; v += 32) {
        const uint4 xv = sh_ldg_act_u4(x_u4 + v);
        const uint4 wv = sh_ldg_weight_na_u4(w_u4 + v);
        const float2 x0 = sh_bf16x2_to_f2(xv.x);
        const float2 w0 = sh_bf16x2_to_f2(wv.x);
        acc = fmaf(x0.x, w0.x, acc);
        acc = fmaf(x0.y, w0.y, acc);
        const float2 x1 = sh_bf16x2_to_f2(xv.y);
        const float2 w1 = sh_bf16x2_to_f2(wv.y);
        acc = fmaf(x1.x, w1.x, acc);
        acc = fmaf(x1.y, w1.y, acc);
        const float2 x2 = sh_bf16x2_to_f2(xv.z);
        const float2 w2 = sh_bf16x2_to_f2(wv.z);
        acc = fmaf(x2.x, w2.x, acc);
        acc = fmaf(x2.y, w2.y, acc);
        const float2 x3 = sh_bf16x2_to_f2(xv.w);
        const float2 w3 = sh_bf16x2_to_f2(wv.w);
        acc = fmaf(x3.x, w3.x, acc);
        acc = fmaf(x3.y, w3.y, acc);
    }
    acc = sh_warp_reduce_sum_f32(acc);
    if (lane == 0 && bias_dtype != 0) {
        acc += sh_ldg_bias_opt(bias_ptr, row_id, bias_dtype);
    }
    return acc;
}

__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_bf16_x_norm_init_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ x_norms_out,
    int32_t* __restrict__ cand_counts_out,
    int batch_m,
    int hidden_k) {
    __shared__ float sh_wsum[SCREEN_WARPS];
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch_m) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(m_idx) * hidden_k;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
    const int n_vec8 = hidden_k >> 3;
    float sum_sq = 0.0f;
    for (int v = tid; v < n_vec8; v += SCREEN_THREADS) {
        const uint4 xv = sh_ldg_act_u4(x_u4 + v);
        const float2 x0 = sh_bf16x2_to_f2(xv.x);
        sum_sq = fmaf(x0.x, x0.x, sum_sq);
        sum_sq = fmaf(x0.y, x0.y, sum_sq);
        const float2 x1 = sh_bf16x2_to_f2(xv.y);
        sum_sq = fmaf(x1.x, x1.x, sum_sq);
        sum_sq = fmaf(x1.y, x1.y, sum_sq);
        const float2 x2 = sh_bf16x2_to_f2(xv.z);
        sum_sq = fmaf(x2.x, x2.x, sum_sq);
        sum_sq = fmaf(x2.y, x2.y, sum_sq);
        const float2 x3 = sh_bf16x2_to_f2(xv.w);
        sum_sq = fmaf(x3.x, x3.x, sum_sq);
        sum_sq = fmaf(x3.y, x3.y, sum_sq);
    }
    sum_sq = sh_warp_reduce_sum_f32(sum_sq);
    if (lane == 0) {
        sh_wsum[w] = sum_sq;
    }
    __syncthreads();
    if (tid == 0) {
        float total = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
        x_norms_out[m_idx] = sqrtf(fmaxf(total, 0.0f));
        cand_counts_out[m_idx] = 0;
    }
}

template <int GROUP_SIZE>
__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_bf16_stage1_coarse_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ x_norms,
    const uint8_t* __restrict__ q2_packed,
    const void* __restrict__ q2_scales,
    const float* __restrict__ res_l2_norms,
    const void* __restrict__ bias_ptr,
    float* __restrict__ row_ub,
    float* __restrict__ cta_top_c_vals,
    int32_t* __restrict__ cta_top_c_idxs,
    float* __restrict__ cta_top_lb_vals,
    int batch_m,
    int vocab_size,
    int hidden_k,
    bool scales_fp16,
    int bias_dtype,
    int k_eff) {
    static_assert(GROUP_SIZE == 32 || GROUP_SIZE == 64 || GROUP_SIZE == 128,
                  "GROUP_SIZE must be 32, 64, or 128");
    constexpr int LANES_PER_GRP = GROUP_SIZE / 16;
    constexpr int GROUPS_PER_STEP = 32 / LANES_PER_GRP;
    constexpr int U32_PER_GROUP = GROUP_SIZE / 16;

    __shared__ float sh_top_c_val[SCREEN_MAX_K];
    __shared__ int32_t sh_top_c_idx[SCREEN_MAX_K];
    __shared__ float sh_top_lb_val[SCREEN_MAX_K];
    __shared__ float sh_cand_c_val[SCREEN_WARPS];
    __shared__ int32_t sh_cand_c_idx[SCREEN_WARPS];
    __shared__ float sh_cand_lb_val[SCREEN_WARPS];
    __shared__ float sh_min_c_val;
    __shared__ int32_t sh_min_c_idx;
    __shared__ int sh_min_c_pos;
    __shared__ float sh_min_lb_val;
    __shared__ int sh_min_lb_pos;

    const int m_idx = static_cast<int>(blockIdx.y);
    if (m_idx >= batch_m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int cta_id = static_cast<int>(blockIdx.x);
    const int num_ctas = static_cast<int>(gridDim.x);

    const bool top1_only = (k_eff <= 1);
    if (!top1_only) {
        if (tid < SCREEN_MAX_K) {
            sh_top_c_val[tid] = -1e30f;
            sh_top_c_idx[tid] = -1;
            sh_top_lb_val[tid] = -1e30f;
        }
        if (tid == 0) {
            sh_min_c_val = -1e30f;
            sh_min_c_idx = -1;
            sh_min_c_pos = 0;
            sh_min_lb_val = -1e30f;
            sh_min_lb_pos = 0;
        }
        __syncthreads();
    }

    const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(m_idx) * hidden_k;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
    const float x_norm = x_norms[m_idx];
    const int n_groups = hidden_k / GROUP_SIZE;
    const int64_t row_u32_stride = static_cast<int64_t>(hidden_k) >> 4;
    const uint32_t* q2_u32 = reinterpret_cast<const uint32_t*>(q2_packed);
    float* row_ub_m = row_ub + static_cast<int64_t>(m_idx) * vocab_size;

    const int grp_in_warp = lane / LANES_PER_GRP;
    const int seg = lane & (LANES_PER_GRP - 1);

    float best_c_val = -1e30f;
    int32_t best_c_idx = -1;
    float best_lb_val = -1e30f;

    const int total_warps = num_ctas * SCREEN_WARPS;
    for (int r_base = cta_id * SCREEN_WARPS; r_base < vocab_size; r_base += total_warps) {
        const int r = r_base + w;
        const bool r_valid = (r < vocab_size);

        float s_coarse = 0.0f;
        if (r_valid) {
            const uint32_t* q_row = q2_u32 + static_cast<int64_t>(r) * row_u32_stride;
            const int64_t rg_base = static_cast<int64_t>(r) * n_groups;

            for (int g_base = 0; g_base < n_groups; g_base += GROUPS_PER_STEP) {
                const int g = g_base + grp_in_warp;
                float gdot = 0.0f;
                if (g < n_groups) {
                    const uint32_t q32 = sh_ldg_weight_na_u32(
                        q_row + static_cast<int64_t>(g) * U32_PER_GROUP + seg);
                    const int vec_off = (g * GROUP_SIZE + seg * 16) >> 3;
                    const uint4 xv0 = sh_ldg_act_u4(x_u4 + vec_off);
                    const uint4 xv1 = sh_ldg_act_u4(x_u4 + vec_off + 1);
                    gdot = sh_q2_dot_bf16x8(q32 & 0xFFFFu, xv0) +
                           sh_q2_dot_bf16x8(q32 >> 16, xv1);
                }

                #pragma unroll
                for (int off = LANES_PER_GRP >> 1; off >= 1; off >>= 1) {
                    gdot += __shfl_down_sync(0xFFFFFFFFu, gdot, off);
                }

                if (seg == 0 && g < n_groups) {
                    const float sc = sh_ldg_scale_opt(q2_scales, rg_base + g, scales_fp16);
                    s_coarse = fmaf(gdot, sc, s_coarse);
                }
            }

            s_coarse = sh_warp_reduce_sum_f32(s_coarse);
        }

        float ub = -1e30f;
        float lb = -1e30f;
        if (r_valid && lane == 0) {
            if (bias_dtype != 0) {
                s_coarse += sh_ldg_bias_opt(bias_ptr, r, bias_dtype);
            }
            const float rad = x_norm * res_l2_norms[r];
            const float rad_safe = rad * (1.0f + 1e-5f) + 1e-4f * (fabsf(s_coarse) + 1.0f);
            ub = s_coarse + rad_safe;
            lb = s_coarse - rad_safe;
            row_ub_m[r] = ub;
            if (top1_only) {
                if (sh_cand_better(s_coarse, r, best_c_val, best_c_idx)) {
                    best_c_val = s_coarse;
                    best_c_idx = r;
                }
                if (lb > best_lb_val) {
                    best_lb_val = lb;
                }
            }
        }

        if (!top1_only) {
            int beat = 0;
            if (lane == 0) {
                sh_cand_c_val[w] = r_valid ? s_coarse : -1e30f;
                sh_cand_c_idx[w] = r_valid ? r : -1;
                sh_cand_lb_val[w] = r_valid ? lb : -1e30f;
                if (r_valid && (sh_cand_better(s_coarse, r, sh_min_c_val, sh_min_c_idx) ||
                                lb > sh_min_lb_val)) {
                    beat = 1;
                }
            }
            if (__syncthreads_or(beat)) {
                if (tid == 0) {
                    for (int c = 0; c < SCREEN_WARPS; ++c) {
                        const float cv = sh_cand_c_val[c];
                        const int32_t ci = sh_cand_c_idx[c];
                        if (ci >= 0 && sh_cand_better(cv, ci, sh_min_c_val, sh_min_c_idx)) {
                            sh_top_c_val[sh_min_c_pos] = cv;
                            sh_top_c_idx[sh_min_c_pos] = ci;
                            int worst = 0;
                            float wv = sh_top_c_val[0];
                            int32_t wi = sh_top_c_idx[0];
                            for (int j = 1; j < k_eff; ++j) {
                                if (sh_cand_better(wv, wi, sh_top_c_val[j], sh_top_c_idx[j])) {
                                    worst = j;
                                    wv = sh_top_c_val[j];
                                    wi = sh_top_c_idx[j];
                                }
                            }
                            sh_min_c_pos = worst;
                            sh_min_c_val = wv;
                            sh_min_c_idx = wi;
                        }
                        const float lv = sh_cand_lb_val[c];
                        if (ci >= 0 && lv > sh_min_lb_val) {
                            sh_top_lb_val[sh_min_lb_pos] = lv;
                            int worst = 0;
                            float wv = sh_top_lb_val[0];
                            for (int j = 1; j < k_eff; ++j) {
                                if (sh_top_lb_val[j] < wv) {
                                    worst = j;
                                    wv = sh_top_lb_val[j];
                                }
                            }
                            sh_min_lb_pos = worst;
                            sh_min_lb_val = wv;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (top1_only) {
        if (lane == 0) {
            sh_cand_c_val[w] = best_c_val;
            sh_cand_c_idx[w] = best_c_idx;
            sh_cand_lb_val[w] = best_lb_val;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_cand_c_val[0];
            int32_t bi = sh_cand_c_idx[0];
            float blb = sh_cand_lb_val[0];
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_cand_better(sh_cand_c_val[i], sh_cand_c_idx[i], bv, bi)) {
                    bv = sh_cand_c_val[i];
                    bi = sh_cand_c_idx[i];
                }
                if (sh_cand_lb_val[i] > blb) {
                    blb = sh_cand_lb_val[i];
                }
            }
            const int64_t out_off = static_cast<int64_t>(m_idx) * num_ctas + cta_id;
            cta_top_c_vals[out_off] = bv;
            cta_top_c_idxs[out_off] = bi;
            cta_top_lb_vals[out_off] = blb;
        }
    } else {
        if (tid == 0) {
            for (int i = 1; i < k_eff; ++i) {
                const float kv = sh_top_c_val[i];
                const int32_t ki = sh_top_c_idx[i];
                int j = i - 1;
                while (j >= 0 && sh_cand_better(kv, ki, sh_top_c_val[j], sh_top_c_idx[j])) {
                    sh_top_c_val[j + 1] = sh_top_c_val[j];
                    sh_top_c_idx[j + 1] = sh_top_c_idx[j];
                    --j;
                }
                sh_top_c_val[j + 1] = kv;
                sh_top_c_idx[j + 1] = ki;

                const float lv = sh_top_lb_val[i];
                int jl = i - 1;
                while (jl >= 0 && lv > sh_top_lb_val[jl]) {
                    sh_top_lb_val[jl + 1] = sh_top_lb_val[jl];
                    --jl;
                }
                sh_top_lb_val[jl + 1] = lv;
            }
            const int64_t base_off =
                (static_cast<int64_t>(m_idx) * num_ctas + cta_id) * k_eff;
            for (int i = 0; i < k_eff; ++i) {
                cta_top_c_vals[base_off + i] = sh_top_c_val[i];
                cta_top_c_idxs[base_off + i] = sh_top_c_idx[i];
                cta_top_lb_vals[base_off + i] = sh_top_lb_val[i];
            }
        }
    }
}

__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_bf16_seed_threshold_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    const void* __restrict__ bias_ptr,
    const float* __restrict__ cta_top_c_vals,
    const int32_t* __restrict__ cta_top_c_idxs,
    const float* __restrict__ cta_top_lb_vals,
    float* __restrict__ thresh_out,
    int32_t* __restrict__ seed_row0_out,
    int batch_m,
    int vocab_size,
    int hidden_k,
    int bias_dtype,
    int num_ctas,
    int k_eff) {
    __shared__ float sh_wval[SCREEN_WARPS];
    __shared__ int32_t sh_widx[SCREEN_WARPS];
    __shared__ int32_t sh_wsrc[SCREEN_WARPS];
    __shared__ int32_t sh_seed_idx[SCREEN_MAX_K];
    __shared__ float sh_seed_exact[SCREEN_MAX_K];
    __shared__ float sh_kth_lb;
    __shared__ int32_t sh_win_cta;

    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch_m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;

    if (tid < SCREEN_MAX_K) {
        sh_seed_idx[tid] = -1;
        sh_seed_exact[tid] = -1e30f;
    }
    __syncthreads();

    const int64_t cta_base = (static_cast<int64_t>(m_idx) * num_ctas + tid) * k_eff;

    // 1. K-way exact merge across Stage-1 CTAs for top-K distinct coarse seed rows.
    int ptr_c = 0;
    float cur_cv = -1e30f;
    int32_t cur_ci = -1;
    if (tid < num_ctas && k_eff > 0) {
        cur_cv = cta_top_c_vals[cta_base];
        cur_ci = cta_top_c_idxs[cta_base];
    }
    for (int k = 0; k < k_eff; ++k) {
        float bv = cur_cv;
        int32_t bi = cur_ci;
        int32_t bs = tid;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            const int32_t os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (sh_cand_better(ov, oi, bv, bi)) {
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
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_cand_better(sh_wval[i], sh_widx[i], gv, gi)) {
                    gv = sh_wval[i];
                    gi = sh_widx[i];
                    gs = sh_wsrc[i];
                }
            }
            sh_seed_idx[k] = gi;
            sh_win_cta = (gi >= 0) ? gs : -1;
        }
        __syncthreads();
        if (tid == sh_win_cta) {
            ++ptr_c;
            if (ptr_c < k_eff) {
                cur_cv = cta_top_c_vals[cta_base + ptr_c];
                cur_ci = cta_top_c_idxs[cta_base + ptr_c];
            } else {
                cur_cv = -1e30f;
                cur_ci = -1;
            }
        }
    }

    // 2. K-way exact merge across Stage-1 CTAs for exact global K-th largest LB.
    int ptr_lb = 0;
    float cur_lb = (tid < num_ctas && k_eff > 0) ? cta_top_lb_vals[cta_base] : -1e30f;
    for (int k = 0; k < k_eff; ++k) {
        float bv = cur_lb;
        int32_t bs = tid;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (ov > bv) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            sh_wval[w] = bv;
            sh_wsrc[w] = bs;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = sh_wval[0];
            int32_t gs = sh_wsrc[0];
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_wval[i] > gv) {
                    gv = sh_wval[i];
                    gs = sh_wsrc[i];
                }
            }
            if (k == k_eff - 1) {
                sh_kth_lb = gv;
            }
            sh_win_cta = gs;
        }
        __syncthreads();
        if (tid == sh_win_cta) {
            ++ptr_lb;
            cur_lb = (ptr_lb < k_eff) ? cta_top_lb_vals[cta_base + ptr_lb] : -1e30f;
        }
    }

    // 3. Evaluate exact BF16 dot product on the K seed rows (4 warps in parallel).
    const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(m_idx) * hidden_k;
    for (int j = w; j < k_eff; j += SCREEN_WARPS) {
        const int row_id = sh_seed_idx[j];
        if (row_id >= 0 && row_id < vocab_size) {
            const float sc = sh_eval_exact_bf16_row(
                row_id, x_row, w_bf16, bias_ptr, bias_dtype, hidden_k, lane);
            if (lane == 0) {
                sh_seed_exact[j] = sc;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float t_exact = 1e30f;
        int valid_cnt = 0;
        for (int j = 0; j < k_eff; ++j) {
            if (sh_seed_idx[j] >= 0) {
                if (sh_seed_exact[j] < t_exact) {
                    t_exact = sh_seed_exact[j];
                }
                ++valid_cnt;
            }
        }
        if (valid_cnt < k_eff) {
            t_exact = -1e30f;
        }
        thresh_out[m_idx] = fmaxf(sh_kth_lb, t_exact);
        seed_row0_out[m_idx] = (sh_seed_idx[0] >= 0) ? sh_seed_idx[0] : 0;
    }
}

__global__ void __launch_bounds__(SCREEN_THREADS, 4)
screened_bf16_stage2_refine_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    const void* __restrict__ bias_ptr,
    const int32_t* __restrict__ cand_rows,
    const int32_t* __restrict__ cand_counts,
    float* __restrict__ stage2_vals,
    int32_t* __restrict__ stage2_idxs,
    int batch_m,
    int vocab_size,
    int hidden_k,
    int bias_dtype,
    int k_eff,
    float softcap) {
    __shared__ float sh_top_val[SCREEN_MAX_K];
    __shared__ int32_t sh_top_idx[SCREEN_MAX_K];
    __shared__ float sh_cand_val[SCREEN_WARPS];
    __shared__ int32_t sh_cand_idx[SCREEN_WARPS];
    __shared__ float sh_min_val;
    __shared__ int32_t sh_min_idx;
    __shared__ int sh_min_pos;

    const int m_idx = static_cast<int>(blockIdx.y);
    if (m_idx >= batch_m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int cta_id = static_cast<int>(blockIdx.x);
    const int num_ctas = static_cast<int>(gridDim.x);

    const bool top1_only = (k_eff <= 1);
    if (!top1_only) {
        if (tid < SCREEN_MAX_K) {
            sh_top_val[tid] = -1e30f;
            sh_top_idx[tid] = -1;
        }
        if (tid == 0) {
            sh_min_val = -1e30f;
            sh_min_idx = -1;
            sh_min_pos = 0;
        }
        __syncthreads();
    }

    const int n_cands = cand_counts[m_idx];
    const int32_t* cand_m = cand_rows + static_cast<int64_t>(m_idx) * vocab_size;
    const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(m_idx) * hidden_k;

    float best_val = -1e30f;
    int32_t best_idx = -1;

    const int total_warps = num_ctas * SCREEN_WARPS;
    for (int idx_base = cta_id * SCREEN_WARPS; idx_base < n_cands; idx_base += total_warps) {
        const int idx = idx_base + w;
        const bool valid = (idx < n_cands);
        int32_t row_id = -1;
        float score = -1e30f;

        if (valid) {
            row_id = cand_m[idx];
            if (row_id >= 0 && row_id < vocab_size) {
                score = sh_eval_exact_bf16_row(
                    row_id, x_row, w_bf16, bias_ptr, bias_dtype, hidden_k, lane);
                score = sh_apply_softcap(score, softcap);
            } else {
                row_id = -1;
            }
        }

        if (top1_only) {
            if (lane == 0 && row_id >= 0 && sh_cand_better(score, row_id, best_val, best_idx)) {
                best_val = score;
                best_idx = row_id;
            }
        } else {
            int beat = 0;
            if (lane == 0) {
                sh_cand_val[w] = (row_id >= 0) ? score : -1e30f;
                sh_cand_idx[w] = row_id;
                if (row_id >= 0 && sh_cand_better(score, row_id, sh_min_val, sh_min_idx)) {
                    beat = 1;
                }
            }
            if (__syncthreads_or(beat)) {
                if (tid == 0) {
                    for (int c = 0; c < SCREEN_WARPS; ++c) {
                        const float cv = sh_cand_val[c];
                        const int32_t ci = sh_cand_idx[c];
                        if (ci >= 0 && sh_cand_better(cv, ci, sh_min_val, sh_min_idx)) {
                            sh_top_val[sh_min_pos] = cv;
                            sh_top_idx[sh_min_pos] = ci;
                            int worst = 0;
                            float wv = sh_top_val[0];
                            int32_t wi = sh_top_idx[0];
                            for (int j = 1; j < k_eff; ++j) {
                                if (sh_cand_better(wv, wi, sh_top_val[j], sh_top_idx[j])) {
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

    if (top1_only) {
        if (lane == 0) {
            sh_cand_val[w] = best_val;
            sh_cand_idx[w] = best_idx;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_cand_val[0];
            int32_t bi = sh_cand_idx[0];
            for (int i = 1; i < SCREEN_WARPS; ++i) {
                if (sh_cand_better(sh_cand_val[i], sh_cand_idx[i], bv, bi)) {
                    bv = sh_cand_val[i];
                    bi = sh_cand_idx[i];
                }
            }
            const int64_t out_off = static_cast<int64_t>(m_idx) * num_ctas + cta_id;
            stage2_vals[out_off] = bv;
            stage2_idxs[out_off] = bi;
        }
    } else {
        if (tid == 0) {
            for (int i = 1; i < k_eff; ++i) {
                const float kv = sh_top_val[i];
                const int32_t ki = sh_top_idx[i];
                int j = i - 1;
                while (j >= 0 && sh_cand_better(kv, ki, sh_top_val[j], sh_top_idx[j])) {
                    sh_top_val[j + 1] = sh_top_val[j];
                    sh_top_idx[j + 1] = sh_top_idx[j];
                    --j;
                }
                sh_top_val[j + 1] = kv;
                sh_top_idx[j + 1] = ki;
            }
            const int64_t base_off =
                (static_cast<int64_t>(m_idx) * num_ctas + cta_id) * k_eff;
            for (int i = 0; i < k_eff; ++i) {
                stage2_vals[base_off + i] = sh_top_val[i];
                stage2_idxs[base_off + i] = sh_top_idx[i];
            }
        }
    }
}

static void launch_screened_bf16_pipeline(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_bf16,
    const torch::Tensor& q2_packed,
    const torch::Tensor& q2_scales,
    const torch::Tensor& res_l2_norms,
    int64_t k_req,
    int64_t group_size,
    const c10::optional<torch::Tensor>& bias_opt,
    double final_logit_softcapping,
    float* out_vals_ptr,
    int64_t* out_idxs_ptr,
    int32_t* survivor_counts_ptr,
    const c10::optional<torch::Tensor>& survivor_buf_opt) {
    TORCH_CHECK(x_bf16.is_cuda() && w_bf16.is_cuda() && q2_packed.is_cuda() &&
                q2_scales.is_cuda() && res_l2_norms.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16, "x_bf16 must be bfloat16");
    TORCH_CHECK(w_bf16.scalar_type() == torch::kBFloat16, "w_bf16 must be bfloat16");
    TORCH_CHECK(q2_packed.scalar_type() == torch::kByte, "q2_packed must be uint8");
    const bool scales_fp16 = (q2_scales.scalar_type() == torch::kFloat16);
    TORCH_CHECK(scales_fp16 || q2_scales.scalar_type() == torch::kFloat32,
                "q2_scales must be float16 or float32");
    TORCH_CHECK(res_l2_norms.scalar_type() == torch::kFloat32, "res_l2_norms must be float32");
    TORCH_CHECK(w_bf16.dim() == 2, "w_bf16 must be 2D [V, K]");
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                "group_size must be 32, 64, or 128");
    TORCH_CHECK(k_req >= 1 && k_req <= SCREEN_MAX_K, "top_k must be in [1, 64]");

    const int64_t vocab_size = w_bf16.size(0);
    const int64_t hidden_k = w_bf16.size(1);
    TORCH_CHECK(vocab_size > 0 && hidden_k > 0, "w_bf16 must be non-empty");
    TORCH_CHECK((hidden_k % group_size) == 0, "hidden_k must be divisible by group_size");
    TORCH_CHECK((x_bf16.numel() % hidden_k) == 0, "x_bf16 numel must be divisible by hidden_k");

    const int64_t batch_m = x_bf16.numel() / hidden_k;
    if (batch_m == 0) {
        return;
    }

    auto x_c = x_bf16.contiguous();
    if ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15u) != 0u) {
        x_c = x_c.clone();
    }
    auto w_c = w_bf16.contiguous();
    if ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 15u) != 0u) {
        w_c = w_c.clone();
    }
    auto q2_c = q2_packed.contiguous();
    if ((reinterpret_cast<uintptr_t>(q2_c.data_ptr()) & 15u) != 0u) {
        q2_c = q2_c.clone();
    }
    auto qs_c = q2_scales.contiguous();
    auto rn_c = res_l2_norms.contiguous();

    const int64_t n_groups = hidden_k / group_size;
    TORCH_CHECK(static_cast<int64_t>(q2_c.nbytes()) >= vocab_size * (hidden_k / 4),
                "q2_packed buffer too small");
    TORCH_CHECK(qs_c.numel() >= vocab_size * n_groups, "q2_scales buffer too small");
    TORCH_CHECK(rn_c.numel() >= vocab_size, "res_l2_norms buffer too small");

    const void* bias_ptr = nullptr;
    int bias_dtype = 0;
    torch::Tensor bias_c;
    if (bias_opt.has_value() && bias_opt.value().defined() && bias_opt.value().numel() > 0) {
        bias_c = bias_opt.value().contiguous();
        TORCH_CHECK(bias_c.is_cuda() && bias_c.numel() >= vocab_size,
                    "bias must be a CUDA tensor with >= vocab_size elements");
        if (bias_c.scalar_type() == torch::kBFloat16) {
            bias_dtype = 1;
        } else if (bias_c.scalar_type() == torch::kFloat16) {
            bias_dtype = 2;
        } else if (bias_c.scalar_type() == torch::kFloat32) {
            bias_dtype = 3;
        } else {
            TORCH_CHECK(false, "bias must be bfloat16, float16, or float32");
        }
        bias_ptr = bias_c.data_ptr();
    }

    const int k_eff = static_cast<int>(k_req < vocab_size ? k_req : vocab_size);
    const cudaDeviceProp* dev_prop = at::cuda::getCurrentDeviceProperties();
    const int sm_count = (dev_prop->multiProcessorCount > 0) ? dev_prop->multiProcessorCount : 58;
    int num_ctas_s1 = sm_count;
    const int max_useful = static_cast<int>((vocab_size + SCREEN_WARPS - 1) / SCREEN_WARPS);
    if (num_ctas_s1 > max_useful) num_ctas_s1 = max_useful;
    if (num_ctas_s1 > SCREEN_MAX_CTAS) num_ctas_s1 = SCREEN_MAX_CTAS;
    if (num_ctas_s1 < 1) num_ctas_s1 = 1;
    const int num_ctas_s2 = num_ctas_s1;

    auto opts_f32 = x_c.options().dtype(torch::kFloat32);
    auto opts_i32 = x_c.options().dtype(torch::kInt32);
    auto x_norms_buf = torch::empty({batch_m}, opts_f32);
    auto row_ub_buf = torch::empty({batch_m, vocab_size}, opts_f32);
    auto cta_top_c_vals = torch::empty({batch_m, num_ctas_s1, k_eff}, opts_f32);
    auto cta_top_c_idxs = torch::empty({batch_m, num_ctas_s1, k_eff}, opts_i32);
    auto cta_top_lb_vals = torch::empty({batch_m, num_ctas_s1, k_eff}, opts_f32);
    auto thresh_buf = torch::empty({batch_m}, opts_f32);
    auto seed_row0_buf = torch::empty({batch_m}, opts_i32);
    torch::Tensor cand_rows_buf;
    if (survivor_buf_opt.has_value() && survivor_buf_opt.value().defined() &&
        survivor_buf_opt.value().numel() >= batch_m * vocab_size) {
        cand_rows_buf = survivor_buf_opt.value();
        TORCH_CHECK(cand_rows_buf.is_cuda() && cand_rows_buf.scalar_type() == torch::kInt32 &&
                    cand_rows_buf.is_contiguous(),
                    "survivor_buf must be contiguous CUDA int32 tensor with >= M*V elements");
    } else {
        cand_rows_buf = torch::empty({batch_m, vocab_size}, opts_i32);
    }
    auto stage2_vals_buf = torch::empty({batch_m, num_ctas_s2, k_eff}, opts_f32);
    auto stage2_idxs_buf = torch::empty({batch_m, num_ctas_s2, k_eff}, opts_i32);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const __nv_bfloat16* x_ptr =
        reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>());
    const __nv_bfloat16* w_ptr =
        reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr<at::BFloat16>());
    const float softcap = static_cast<float>(final_logit_softcapping);

    const dim3 grid_init(static_cast<unsigned int>(batch_m), 1u, 1u);
    screened_bf16_x_norm_init_kernel<<<grid_init, SCREEN_THREADS, 0, stream>>>(
        x_ptr,
        x_norms_buf.data_ptr<float>(),
        survivor_counts_ptr,
        static_cast<int>(batch_m),
        static_cast<int>(hidden_k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 grid_s1(
        static_cast<unsigned int>(num_ctas_s1),
        static_cast<unsigned int>(batch_m),
        1u);
    if (group_size == 64) {
        screened_bf16_stage1_coarse_kernel<64><<<grid_s1, SCREEN_THREADS, 0, stream>>>(
            x_ptr, x_norms_buf.data_ptr<float>(), q2_c.data_ptr<uint8_t>(),
            qs_c.data_ptr(), rn_c.data_ptr<float>(), bias_ptr,
            row_ub_buf.data_ptr<float>(),
            cta_top_c_vals.data_ptr<float>(), cta_top_c_idxs.data_ptr<int32_t>(),
            cta_top_lb_vals.data_ptr<float>(),
            static_cast<int>(batch_m), static_cast<int>(vocab_size),
            static_cast<int>(hidden_k), scales_fp16, bias_dtype, k_eff);
    } else if (group_size == 32) {
        screened_bf16_stage1_coarse_kernel<32><<<grid_s1, SCREEN_THREADS, 0, stream>>>(
            x_ptr, x_norms_buf.data_ptr<float>(), q2_c.data_ptr<uint8_t>(),
            qs_c.data_ptr(), rn_c.data_ptr<float>(), bias_ptr,
            row_ub_buf.data_ptr<float>(),
            cta_top_c_vals.data_ptr<float>(), cta_top_c_idxs.data_ptr<int32_t>(),
            cta_top_lb_vals.data_ptr<float>(),
            static_cast<int>(batch_m), static_cast<int>(vocab_size),
            static_cast<int>(hidden_k), scales_fp16, bias_dtype, k_eff);
    } else {
        screened_bf16_stage1_coarse_kernel<128><<<grid_s1, SCREEN_THREADS, 0, stream>>>(
            x_ptr, x_norms_buf.data_ptr<float>(), q2_c.data_ptr<uint8_t>(),
            qs_c.data_ptr(), rn_c.data_ptr<float>(), bias_ptr,
            row_ub_buf.data_ptr<float>(),
            cta_top_c_vals.data_ptr<float>(), cta_top_c_idxs.data_ptr<int32_t>(),
            cta_top_lb_vals.data_ptr<float>(),
            static_cast<int>(batch_m), static_cast<int>(vocab_size),
            static_cast<int>(hidden_k), scales_fp16, bias_dtype, k_eff);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    screened_bf16_seed_threshold_kernel<<<grid_init, SCREEN_THREADS, 0, stream>>>(
        x_ptr, w_ptr, bias_ptr,
        cta_top_c_vals.data_ptr<float>(), cta_top_c_idxs.data_ptr<int32_t>(),
        cta_top_lb_vals.data_ptr<float>(),
        thresh_buf.data_ptr<float>(), seed_row0_buf.data_ptr<int32_t>(),
        static_cast<int>(batch_m), static_cast<int>(vocab_size),
        static_cast<int>(hidden_k), bias_dtype, num_ctas_s1, k_eff);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int filter_blocks_x =
        static_cast<int>((vocab_size + 255) / 256) < 256
            ? static_cast<int>((vocab_size + 255) / 256)
            : 256;
    const dim3 grid_filter(
        static_cast<unsigned int>(filter_blocks_x > 0 ? filter_blocks_x : 1),
        static_cast<unsigned int>(batch_m),
        1u);
    screened_head_filter_kernel<<<grid_filter, 256, 0, stream>>>(
        row_ub_buf.data_ptr<float>(),
        thresh_buf.data_ptr<float>(),
        cand_rows_buf.data_ptr<int32_t>(),
        survivor_counts_ptr,
        static_cast<int>(batch_m),
        static_cast<int>(vocab_size),
        softcap);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 grid_s2(
        static_cast<unsigned int>(num_ctas_s2),
        static_cast<unsigned int>(batch_m),
        1u);
    screened_bf16_stage2_refine_kernel<<<grid_s2, SCREEN_THREADS, 0, stream>>>(
        x_ptr, w_ptr, bias_ptr,
        cand_rows_buf.data_ptr<int32_t>(),
        survivor_counts_ptr,
        stage2_vals_buf.data_ptr<float>(),
        stage2_idxs_buf.data_ptr<int32_t>(),
        static_cast<int>(batch_m),
        static_cast<int>(vocab_size),
        static_cast<int>(hidden_k),
        bias_dtype,
        k_eff,
        softcap);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    screened_head_final_merge_kernel<<<grid_init, SCREEN_THREADS, 0, stream>>>(
        stage2_vals_buf.data_ptr<float>(),
        stage2_idxs_buf.data_ptr<int32_t>(),
        seed_row0_buf.data_ptr<int32_t>(),
        out_vals_ptr,
        out_idxs_ptr,
        nullptr,
        nullptr,
        nullptr,
        0,
        static_cast<int>(batch_m),
        num_ctas_s2,
        k_eff);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> mate_cuda_screened_bf16_lm_head_argmax(
    torch::Tensor x_bf16,
    torch::Tensor w_bf16,
    torch::Tensor q2_packed,
    torch::Tensor q2_scales,
    torch::Tensor res_l2_norms,
    int64_t group_size,
    c10::optional<torch::Tensor> bias_opt,
    double final_logit_softcapping,
    c10::optional<torch::Tensor> out_tok,
    c10::optional<torch::Tensor> out_logit,
    c10::optional<torch::Tensor> survivor_count_out,
    c10::optional<torch::Tensor> survivor_buf) {
    c10::cuda::CUDAGuard device_guard(x_bf16.device());
    TORCH_CHECK(w_bf16.dim() == 2 && w_bf16.size(1) > 0, "w_bf16 must be 2D [V, K]");
    const int64_t hidden_k = w_bf16.size(1);
    const int64_t batch_m = x_bf16.numel() / hidden_k;

    torch::Tensor tok_t;
    if (out_tok.has_value() && out_tok.value().defined() && out_tok.value().numel() > 0) {
        tok_t = out_tok.value();
        TORCH_CHECK(tok_t.is_cuda() && tok_t.scalar_type() == torch::kInt64 &&
                    tok_t.is_contiguous() && tok_t.numel() >= batch_m,
                    "out_tok must be contiguous CUDA int64 tensor with >= M elements");
    } else {
        tok_t = torch::empty({batch_m}, x_bf16.options().dtype(torch::kInt64));
    }

    torch::Tensor logit_t;
    if (out_logit.has_value() && out_logit.value().defined() && out_logit.value().numel() > 0) {
        logit_t = out_logit.value();
        TORCH_CHECK(logit_t.is_cuda() && logit_t.scalar_type() == torch::kFloat32 &&
                    logit_t.is_contiguous() && logit_t.numel() >= batch_m,
                    "out_logit must be contiguous CUDA float32 tensor with >= M elements");
    } else {
        logit_t = torch::empty({batch_m}, x_bf16.options().dtype(torch::kFloat32));
    }

    torch::Tensor surv_t;
    if (survivor_count_out.has_value() && survivor_count_out.value().defined() &&
        survivor_count_out.value().numel() > 0) {
        surv_t = survivor_count_out.value();
        TORCH_CHECK(surv_t.is_cuda() && surv_t.scalar_type() == torch::kInt32 &&
                    surv_t.is_contiguous() && surv_t.numel() >= batch_m,
                    "survivor_count_out must be contiguous CUDA int32 tensor with >= M elements");
    } else {
        surv_t = torch::empty({batch_m}, x_bf16.options().dtype(torch::kInt32));
    }

    launch_screened_bf16_pipeline(
        x_bf16, w_bf16, q2_packed, q2_scales, res_l2_norms,
        1, group_size, bias_opt, final_logit_softcapping,
        logit_t.data_ptr<float>(), tok_t.data_ptr<int64_t>(),
        surv_t.data_ptr<int32_t>(), survivor_buf);
    return {tok_t, logit_t, surv_t};
}

std::vector<torch::Tensor> mate_cuda_screened_bf16_lm_head_topk(
    torch::Tensor x_bf16,
    torch::Tensor w_bf16,
    torch::Tensor q2_packed,
    torch::Tensor q2_scales,
    torch::Tensor res_l2_norms,
    int64_t top_k,
    int64_t group_size,
    c10::optional<torch::Tensor> bias_opt,
    double final_logit_softcapping,
    c10::optional<torch::Tensor> survivor_buf) {
    c10::cuda::CUDAGuard device_guard(x_bf16.device());
    TORCH_CHECK(w_bf16.dim() == 2 && w_bf16.size(1) > 0, "w_bf16 must be 2D [V, K]");
    const int64_t vocab_size = w_bf16.size(0);
    const int64_t hidden_k = w_bf16.size(1);
    const int64_t batch_m = x_bf16.numel() / hidden_k;
    const int64_t k_eff = (top_k < vocab_size) ? top_k : vocab_size;

    auto top_vals = torch::empty({batch_m, k_eff}, x_bf16.options().dtype(torch::kFloat32));
    auto top_idxs = torch::empty({batch_m, k_eff}, x_bf16.options().dtype(torch::kInt64));
    auto surv_cnt = torch::empty({batch_m}, x_bf16.options().dtype(torch::kInt32));

    launch_screened_bf16_pipeline(
        x_bf16, w_bf16, q2_packed, q2_scales, res_l2_norms,
        k_eff, group_size, bias_opt, final_logit_softcapping,
        top_vals.data_ptr<float>(), top_idxs.data_ptr<int64_t>(),
        surv_cnt.data_ptr<int32_t>(), survivor_buf);
    return {top_vals, top_idxs, surv_cnt};
}

void register_screened_head_ops(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("mate_cuda_build_screened_head_index", &mate_cuda_build_screened_head_index,
          "Build 2-bit/1-bit coarse plane and rounded-up FP16 Cauchy-Schwarz err_norms",
          py::arg("packed_u32"),
          py::arg("tile_scales"),
          py::arg("lut_f32"),
          py::arg("vocab_size"),
          py::arg("padded_in"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("a0"),
          py::arg("a1"),
          py::arg("subspace_dim") = 128,
          py::arg("coarse_bits") = 2);

    m.def("mate_cuda_screened_head_argmax_i8", &mate_cuda_screened_head_argmax_i8,
          "Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened Trellis LM-Head argmax",
          py::arg("x_i8"),
          py::arg("x_scales"),
          py::arg("packed_u32"),
          py::arg("tile_scales"),
          py::arg("lut_f32"),
          py::arg("coarse_packed"),
          py::arg("coarse_scales"),
          py::arg("err_norms"),
          py::arg("vocab_size"),
          py::arg("padded_in"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("a0"),
          py::arg("a1"),
          py::arg("subspace_dim") = 128,
          py::arg("coarse_bits") = 2,
          py::arg("final_logit_softcapping") = 0.0,
          py::arg("next_token_out") = py::none(),
          py::arg("token_id_opt") = py::none(),
          py::arg("pos_opt") = py::none(),
          py::arg("seq_len_opt") = py::none(),
          py::arg("max_seq_len") = 0,
          py::arg("cand_counts_out") = py::none());

    m.def("mate_cuda_screened_head_topk_i8", &mate_cuda_screened_head_topk_i8,
          "Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened Trellis LM-Head top-K",
          py::arg("x_i8"),
          py::arg("x_scales"),
          py::arg("packed_u32"),
          py::arg("tile_scales"),
          py::arg("lut_f32"),
          py::arg("coarse_packed"),
          py::arg("coarse_scales"),
          py::arg("err_norms"),
          py::arg("vocab_size"),
          py::arg("padded_in"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("a0"),
          py::arg("a1"),
          py::arg("k") = 1,
          py::arg("subspace_dim") = 128,
          py::arg("coarse_bits") = 2,
          py::arg("final_logit_softcapping") = 0.0);

    m.def("mate_cuda_screened_bf16_lm_head_argmax", &mate_cuda_screened_bf16_lm_head_argmax,
          "Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened BF16 LM-Head argmax",
          py::arg("x_bf16"),
          py::arg("w_bf16"),
          py::arg("q2_packed"),
          py::arg("q2_scales"),
          py::arg("res_l2_norms"),
          py::arg("group_size") = 64,
          py::arg("bias_opt") = py::none(),
          py::arg("final_logit_softcapping") = 0.0,
          py::arg("out_tok") = py::none(),
          py::arg("out_logit") = py::none(),
          py::arg("survivor_count_out") = py::none(),
          py::arg("survivor_buf") = py::none());

    m.def("mate_cuda_screened_bf16_lm_head_topk", &mate_cuda_screened_bf16_lm_head_topk,
          "Bit-exact Two-Stage Cauchy-Schwarz Interval-Screened BF16 LM-Head top-K",
          py::arg("x_bf16"),
          py::arg("w_bf16"),
          py::arg("q2_packed"),
          py::arg("q2_scales"),
          py::arg("res_l2_norms"),
          py::arg("top_k") = 1,
          py::arg("group_size") = 64,
          py::arg("bias_opt") = py::none(),
          py::arg("final_logit_softcapping") = 0.0,
          py::arg("survivor_buf") = py::none());
}

}  // namespace mate_screened_head

