#pragma once

// Bare-metal M=1..16 Poly-ALU Swap-AB IMMA.16832 (s8 x s8 -> s32) Tensor-Core
// Trellis kernel + single-launch fused signed-FWHT/quantize INT8 helpers.
// Included by mate_t2tc.cu after mate_gemv_v3.cuh (with MATE_T2TC_ONLY=1).

#include "mate_gemv_v3.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mate_imma_m8 {

static constexpr int IMMA_M8_WARPS_PER_BLOCK = 4;
static constexpr int IMMA_M8_BLOCK_THREADS = 128;
static constexpr int IMMA_M8_TILE = 8;
static constexpr int IMMA_M8_G_STEP = 4;

__device__ __forceinline__ uint32_t imma_ldg_act_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return *ptr;
#else
    return mate_v3::v3_ldg_nc_u32(ptr);
#endif
}

__device__ __forceinline__ uint32_t imma_dp4a_u8u8(
    uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    uint32_t out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    uint32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ua = (a >> (i * 8)) & 0xFFu;
        const uint32_t ub = (b >> (i * 8)) & 0xFFu;
        acc += ua * ub;
    }
    return acc;
#endif
}

__device__ __forceinline__ int32_t imma_dp4a_u8s8(
    uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    int32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t ua = static_cast<int32_t>((a >> (i * 8)) & 0xFFu);
        const int32_t sb =
            static_cast<int32_t>(static_cast<int8_t>((b >> (i * 8)) & 0xFFu));
        acc += ua * sb;
    }
    return acc;
#endif
}

// Exact 1-op recovery of s = sum_64(x_i8) from xb = -255 * s for all |s| <= 16384.
__device__ __forceinline__ int32_t imma_xsum_from_xbias(int32_t xb) {
    const int32_t v = -xb;
    const int32_t hi = __mulhi(v, -2139062143);
    return ((hi + v) >> 7) - (v >> 31);
}

template <int POS, int L_DEPTH>
__device__ __forceinline__ uint32_t imma_bfe_state(
    uint32_t val, uint32_t depth_bits) {
    if constexpr (L_DEPTH > 0) {
        (void)depth_bits;
        return mate_v3::v3_bfe_u32_c<POS, L_DEPTH>(val);
    } else {
        return mate_v3::v3_bfe_u32<POS>(val, depth_bits);
    }
}

__device__ __forceinline__ void imma_b3_alu_unpack_u4(
    uint4 raw,
    int src_x,
    int src_y,
    int src_z,
    int src_w,
    int mod4,
    uint32_t& prev_w,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& w2) {
    const uint32_t sx = __shfl_sync(0xFFFFFFFFu, raw.x, src_x);
    const uint32_t sy = __shfl_sync(0xFFFFFFFFu, raw.y, src_y);
    const uint32_t sz = __shfl_sync(0xFFFFFFFFu, raw.z, src_z);
    const uint32_t sw = __shfl_sync(0xFFFFFFFFu, raw.w, src_w);
    if (mod4 == 0) {
        prev_w = sw;
        w0 = sx;
        w1 = sy;
        w2 = sz;
    } else if (mod4 == 1) {
        prev_w = sz;
        w0 = sw;
        w1 = sx;
        w2 = sy;
    } else if (mod4 == 2) {
        prev_w = sy;
        w0 = sz;
        w1 = sw;
        w2 = sx;
    } else {
        prev_w = sx;
        w0 = sy;
        w1 = sz;
        w2 = sw;
    }
}

// Signed-s8 Poly-ALU decode: for h = q * ih4_mult, S(q) in [0, 1020],
// dp4a.u32.u32(h, 0x40404040u, 0x00008080u) = 64*(S(q) + 2) + 32768 < 98176 < 2^17.
// Byte 1 holds exact two's-complement s(q) = u(q) - 128 in [-128, +127] and Byte 3 is 0x00,
// so PRMT 0x3351 packs two signed bytes into low 16 bits with zeroed high 16 bits.
__device__ __forceinline__ uint32_t imma_decode4_b3_s8(
    uint32_t win, uint32_t ih4_mult) {
    const uint32_t r0 = imma_dp4a_u8u8(
        mate_v3::v3_bfe_u32_c<0, 10>(win) * ih4_mult, 0x40404040u, 0x00008080u);
    const uint32_t r1 = imma_dp4a_u8u8(
        mate_v3::v3_bfe_u32_c<3, 10>(win) * ih4_mult, 0x40404040u, 0x00008080u);
    const uint32_t r2 = imma_dp4a_u8u8(
        mate_v3::v3_bfe_u32_c<6, 10>(win) * ih4_mult, 0x40404040u, 0x00008080u);
    const uint32_t r3 = imma_dp4a_u8u8(
        mate_v3::v3_bfe_u32_c<9, 10>(win) * ih4_mult, 0x40404040u, 0x00008080u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3351u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3351u);
    return mate_v3::v3_pack_u16_in_u32_pair(p01, p23);
}

__device__ __forceinline__ uint32_t imma_decode4_b3_s8_lut(
    uint32_t win, const uint16_t* sh_pair_lut) {
    const uint32_t p01 = static_cast<uint32_t>(sh_pair_lut[win & 0x1FFFu]);
    const uint32_t p23 = static_cast<uint32_t>(sh_pair_lut[(win >> 6) & 0x1FFFu]);
    return p01 | (p23 << 16);
}

template <int L_DEPTH>
__device__ __forceinline__ uint32_t imma_decode4_b4_s8(
    uint32_t win, uint32_t ih4_mult, uint32_t depth_bits) {
    const uint32_t r0 = imma_dp4a_u8u8(
        imma_bfe_state<0, L_DEPTH>(win, depth_bits) * ih4_mult,
        0x40404040u, 0x00008080u);
    const uint32_t r1 = imma_dp4a_u8u8(
        imma_bfe_state<4, L_DEPTH>(win, depth_bits) * ih4_mult,
        0x40404040u, 0x00008080u);
    const uint32_t r2 = imma_dp4a_u8u8(
        imma_bfe_state<8, L_DEPTH>(win, depth_bits) * ih4_mult,
        0x40404040u, 0x00008080u);
    const uint32_t r3 = imma_dp4a_u8u8(
        imma_bfe_state<12, L_DEPTH>(win, depth_bits) * ih4_mult,
        0x40404040u, 0x00008080u);
    const uint32_t p01 = __byte_perm(r0, r1, 0x3351u);
    const uint32_t p23 = __byte_perm(r2, r3, 0x3351u);
    return mate_v3::v3_pack_u16_in_u32_pair(p01, p23);
}

__device__ __forceinline__ void imma_unpack_decode_row_b3(
    uint4 raw,
    int t_half,
    int s,
    int tid_in_grp,
    uint32_t ih4_mult,
    uint32_t& a_k0,
    uint32_t& a_k16) {
    const int tb = t_half * 6;
    const int mod4 = s & 3;
    const int src_x = tb + ((s * 3 + 2) >> 2);
    const int src_y = tb + ((s * 3 + 1) >> 2);
    const int src_z = tb + ((s * 3) >> 2);
    const int src_w = tb + ((s == 0) ? 5 : (((s * 3) - 1) >> 2));

    uint32_t prev_w, w0, w1, w2;
    imma_b3_alu_unpack_u4(
        raw, src_x, src_y, src_z, src_w, mod4, prev_w, w0, w1, w2);

    uint32_t win0;
    uint32_t win16;
    if (tid_in_grp == 0) {
        win0 = mate_v3::v3_funnelshift_r(prev_w, w0, 25u);
        win16 = w1 >> 9u;
    } else if (tid_in_grp == 1) {
        win0 = w0 >> 5u;
        win16 = mate_v3::v3_funnelshift_r(w1, w2, 21u);
    } else if (tid_in_grp == 2) {
        win0 = mate_v3::v3_funnelshift_r(w0, w1, 17u);
        win16 = w2 >> 1u;
    } else {
        win0 = mate_v3::v3_funnelshift_r(w0, w1, 29u);
        win16 = w2 >> 13u;
    }
    a_k0 = imma_decode4_b3_s8(win0, ih4_mult);
    a_k16 = imma_decode4_b3_s8(win16, ih4_mult);
}

__device__ __forceinline__ void imma_smem_decode_row_b3_lut(
    const uint32_t* sh_tile,
    int g_u32_base,
    int s,
    int tid_in_grp,
    const uint16_t* sh_pair_lut,
    uint32_t& a_k0,
    uint32_t& a_k16) {
    const int w0_off = g_u32_base + s * 3;
    const int prev_off = g_u32_base + ((s == 0) ? 23 : (s * 3 - 1));
    const uint32_t w0 = sh_tile[w0_off];
    const uint32_t w1 = sh_tile[w0_off + 1];
    const uint32_t prev_or_w2 =
        sh_tile[(tid_in_grp == 0) ? prev_off : (w0_off + 2)];

    uint32_t win0;
    uint32_t win16;
    if (tid_in_grp == 0) {
        win0 = mate_v3::v3_funnelshift_r(prev_or_w2, w0, 25u);
        win16 = w1 >> 9u;
    } else if (tid_in_grp == 1) {
        win0 = w0 >> 5u;
        win16 = mate_v3::v3_funnelshift_r(w1, prev_or_w2, 21u);
    } else if (tid_in_grp == 2) {
        win0 = mate_v3::v3_funnelshift_r(w0, w1, 17u);
        win16 = prev_or_w2 >> 1u;
    } else {
        win0 = mate_v3::v3_funnelshift_r(w0, w1, 29u);
        win16 = prev_or_w2 >> 13u;
    }
    a_k0 = imma_decode4_b3_s8_lut(win0, sh_pair_lut);
    a_k16 = imma_decode4_b3_s8_lut(win16, sh_pair_lut);
}

template <int L_DEPTH>
__device__ __forceinline__ void imma_unpack_decode_row_b4(
    uint4 raw,
    int t_half,
    int s,
    int tid_in_grp,
    uint32_t ih4_mult,
    uint32_t b_off_even,
    uint32_t shift_odd,
    uint32_t depth_bits,
    uint32_t& a_k0,
    uint32_t& a_k16) {
    const int src_u4 = t_half * 8 + s;
    const int src_prev = t_half * 8 + ((s + 7) & 7);
    const uint32_t cx = __shfl_sync(0xFFFFFFFFu, raw.x, src_u4);
    const uint32_t cy = __shfl_sync(0xFFFFFFFFu, raw.y, src_u4);
    const uint32_t cz = __shfl_sync(0xFFFFFFFFu, raw.z, src_u4);
    const uint32_t cw = __shfl_sync(0xFFFFFFFFu, raw.w, src_u4);
    const uint32_t prev_w = __shfl_sync(0xFFFFFFFFu, raw.w, src_prev);

    uint32_t win0;
    uint32_t win16;
    if (tid_in_grp == 0) {
        win0 = mate_v3::v3_funnelshift_r(prev_w, cx, b_off_even);
        win16 = mate_v3::v3_funnelshift_r(cy, cz, b_off_even);
    } else if (tid_in_grp == 1) {
        win0 = cx >> shift_odd;
        win16 = cz >> shift_odd;
    } else if (tid_in_grp == 2) {
        win0 = mate_v3::v3_funnelshift_r(cx, cy, b_off_even);
        win16 = mate_v3::v3_funnelshift_r(cz, cw, b_off_even);
    } else {
        win0 = cy >> shift_odd;
        win16 = cw >> shift_odd;
    }
    a_k0 = imma_decode4_b4_s8<L_DEPTH>(win0, ih4_mult, depth_bits);
    a_k16 = imma_decode4_b4_s8<L_DEPTH>(win16, ih4_mult, depth_bits);
}

template <
    int SUBSPACE_DIM,
    int BITS,
    bool W_SCALES_FP16,
    int L_DEPTH,
    int N_TILES,
    bool HAS_X_BIAS = false>
__device__ __forceinline__ void imma_compute_group_step(
    int g,
    uint4 c_lo,
    uint4 c_hi,
    const uint32_t* x_u32,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const void* tile_scales,
    int batch_m,
    int out_features,
    int padded_in_u32,
    int n_groups,
    int group_id,
    int tid_in_grp,
    int r_lo,
    int r_hi,
    int p_lo,
    int p_hi,
    int t_half_lo,
    int t_half_hi,
    int rr,
    uint32_t ih4_mult,
    uint32_t b_off_even,
    uint32_t shift_odd,
    uint32_t eff_depth,
    float w_scale_mul,
    int x_scales_dtype_code,
    float (&acc)[N_TILES][4]) {
    const int64_t tile_idx_lo = static_cast<int64_t>(p_lo) * n_groups + g;
    const int64_t tile_idx_hi = static_cast<int64_t>(p_hi) * n_groups + g;
    const float ws_lo = (r_lo < out_features)
        ? (mate_v3::v3_ldg_tile_scale<W_SCALES_FP16>(tile_scales, tile_idx_lo) *
           w_scale_mul)
        : 0.0f;
    const float ws_hi = (r_hi < out_features)
        ? (mate_v3::v3_ldg_tile_scale<W_SCALES_FP16>(tile_scales, tile_idx_hi) *
           w_scale_mul)
        : 0.0f;

    int32_t tmp[N_TILES][4];
    int32_t xsum_acc[N_TILES];
    int32_t xsum_acc1[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tmp[nt][0] = 0;
        tmp[nt][1] = 0;
        tmp[nt][2] = 0;
        tmp[nt][3] = 0;
        if constexpr (!HAS_X_BIAS) {
            xsum_acc[nt] = 0;
            xsum_acc1[nt] = 0;
        }
    }

    const int g_u32_off = g * (SUBSPACE_DIM >> 2);

    #pragma unroll
    for (int k_step = 0; k_step < SUBSPACE_DIM; k_step += 32) {
        const int s = (rr * SUBSPACE_DIM + k_step) >> 5;
        const uint4 src_raw_hi = (SUBSPACE_DIM == 128) ? c_hi : c_lo;

        uint32_t a0_r, a1_r, a2_r, a3_r;
        if constexpr (BITS == 3) {
            imma_unpack_decode_row_b3(
                c_lo, t_half_lo, s, tid_in_grp, ih4_mult, a0_r, a2_r);
            imma_unpack_decode_row_b3(
                src_raw_hi, t_half_hi, s, tid_in_grp, ih4_mult, a1_r, a3_r);
        } else {
            imma_unpack_decode_row_b4<L_DEPTH>(
                c_lo, t_half_lo, s, tid_in_grp, ih4_mult,
                b_off_even, shift_odd, eff_depth, a0_r, a2_r);
            imma_unpack_decode_row_b4<L_DEPTH>(
                src_raw_hi, t_half_hi, s, tid_in_grp, ih4_mult,
                b_off_even, shift_odd, eff_depth, a1_r, a3_r);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int k0_u32 = g_u32_off + (k_step >> 2) + tid_in_grp;
        const int k16_u32 = k0_u32 + 4;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m_b = nt * IMMA_M8_TILE + group_id;
            uint32_t b0_r = 0u;
            uint32_t b1_r = 0u;
            if (m_b < batch_m) {
                const uint32_t* x_row =
                    x_u32 + static_cast<int64_t>(m_b) * padded_in_u32;
                b0_r = imma_ldg_act_u32(x_row + k0_u32);
                b1_r = imma_ldg_act_u32(x_row + k16_u32);
                if constexpr (!HAS_X_BIAS) {
                    xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, b0_r, xsum_acc[nt]);
                    xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, b1_r, xsum_acc[nt]);
                }
            }
            mate_v3::v3_mma_m16n8k32_s8(
                tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3],
                a0_r, a1_r, a2_r, a3_r,
                b0_r, b1_r,
                tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3]);
        }
#else
        #pragma unroll
        for (int src_t = 0; src_t < 4; ++src_t) {
            const int src_lane = group_id * 4 + src_t;
            const uint32_t w_lo_0 = __shfl_sync(0xFFFFFFFFu, a0_r, src_lane);
            const uint32_t w_hi_0 = __shfl_sync(0xFFFFFFFFu, a1_r, src_lane);
            const uint32_t w_lo_16 = __shfl_sync(0xFFFFFFFFu, a2_r, src_lane);
            const uint32_t w_hi_16 = __shfl_sync(0xFFFFFFFFu, a3_r, src_lane);
            const int w_col0 = g_u32_off + (k_step >> 2) + src_t;
            const int w_col16 = w_col0 + 4;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                uint32_t x0_0 = 0u;
                uint32_t x0_16 = 0u;
                if (m0 < batch_m) {
                    const uint32_t* x_row0 =
                        x_u32 + static_cast<int64_t>(m0) * padded_in_u32;
                    x0_0 = imma_ldg_act_u32(x_row0 + w_col0);
                    x0_16 = imma_ldg_act_u32(x_row0 + w_col16);
                    if constexpr (!HAS_X_BIAS) {
                        xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, x0_0, xsum_acc[nt]);
                        xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, x0_16, xsum_acc[nt]);
                    }
                }
                uint32_t x1_0 = 0u;
                uint32_t x1_16 = 0u;
                if (m1 < batch_m) {
                    const uint32_t* x_row1 =
                        x_u32 + static_cast<int64_t>(m1) * padded_in_u32;
                    x1_0 = imma_ldg_act_u32(x_row1 + w_col0);
                    x1_16 = imma_ldg_act_u32(x_row1 + w_col16);
                    if constexpr (!HAS_X_BIAS) {
                        xsum_acc1[nt] = imma_dp4a_u8s8(0x01010101u, x1_0, xsum_acc1[nt]);
                        xsum_acc1[nt] = imma_dp4a_u8s8(0x01010101u, x1_16, xsum_acc1[nt]);
                    }
                }
                tmp[nt][0] = mate_v3::v3_dp4a_s8(w_lo_0, x0_0, tmp[nt][0]);
                tmp[nt][0] = mate_v3::v3_dp4a_s8(w_lo_16, x0_16, tmp[nt][0]);
                tmp[nt][1] = mate_v3::v3_dp4a_s8(w_lo_0, x1_0, tmp[nt][1]);
                tmp[nt][1] = mate_v3::v3_dp4a_s8(w_lo_16, x1_16, tmp[nt][1]);
                tmp[nt][2] = mate_v3::v3_dp4a_s8(w_hi_0, x0_0, tmp[nt][2]);
                tmp[nt][2] = mate_v3::v3_dp4a_s8(w_hi_16, x0_16, tmp[nt][2]);
                tmp[nt][3] = mate_v3::v3_dp4a_s8(w_hi_0, x1_0, tmp[nt][3]);
                tmp[nt][3] = mate_v3::v3_dp4a_s8(w_hi_16, x1_16, tmp[nt][3]);
            }
        }
#endif
    }

    const float* x_scales_f32 =
        (x_scales_dtype_code == 0) ? reinterpret_cast<const float*>(x_scales) : nullptr;

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
        const int m1 = m0 + 1;
        const int64_t mg0 = static_cast<int64_t>(m0) * n_groups + g;
        const int64_t mg1 = static_cast<int64_t>(m1) * n_groups + g;
        int32_t xsum0 = 0;
        int32_t xsum1 = 0;
        if constexpr (HAS_X_BIAS) {
            if constexpr (SUBSPACE_DIM == 128) {
                if (m0 < batch_m) {
                    const int64_t b0 = mg0 * 2;
                    xsum0 = imma_xsum_from_xbias(mate_v3::v3_ldg_act_i32(x_bias_ptr + b0)) +
                            imma_xsum_from_xbias(mate_v3::v3_ldg_act_i32(x_bias_ptr + b0 + 1));
                }
                if (m1 < batch_m) {
                    const int64_t b1 = mg1 * 2;
                    xsum1 = imma_xsum_from_xbias(mate_v3::v3_ldg_act_i32(x_bias_ptr + b1)) +
                            imma_xsum_from_xbias(mate_v3::v3_ldg_act_i32(x_bias_ptr + b1 + 1));
                }
            } else {
                if (m0 < batch_m) {
                    xsum0 = imma_xsum_from_xbias(mate_v3::v3_ldg_act_i32(x_bias_ptr + mg0));
                }
                if (m1 < batch_m) {
                    xsum1 = imma_xsum_from_xbias(mate_v3::v3_ldg_act_i32(x_bias_ptr + mg1));
                }
            }
            (void)xsum_acc;
            (void)xsum_acc1;
        } else {
            (void)x_bias_ptr;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            int32_t xs_lane = xsum_acc[nt];
            xs_lane += __shfl_xor_sync(0xFFFFFFFFu, xs_lane, 1);
            xs_lane += __shfl_xor_sync(0xFFFFFFFFu, xs_lane, 2);
            xsum0 = __shfl_sync(0xFFFFFFFFu, xs_lane, (2 * tid_in_grp) * 4);
            xsum1 = __shfl_sync(0xFFFFFFFFu, xs_lane, (2 * tid_in_grp + 1) * 4);
            (void)xsum_acc1;
#else
            xsum0 = xsum_acc[nt];
            xsum1 = xsum_acc1[nt];
#endif
        }
        const float xs0 = (m0 < batch_m)
            ? ((x_scales_f32 != nullptr)
                   ? mate_v3::v3_ldg_act_f32(x_scales_f32 + mg0)
                   : mate_v3::v3_load_typed(x_scales, mg0, x_scales_dtype_code))
            : 0.0f;
        const float xs1 = (m1 < batch_m)
            ? ((x_scales_f32 != nullptr)
                   ? mate_v3::v3_ldg_act_f32(x_scales_f32 + mg1)
                   : mate_v3::v3_load_typed(x_scales, mg1, x_scales_dtype_code))
            : 0.0f;

        const int32_t dot0 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][0]) << 1) + xsum0;
        const int32_t dot1 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][1]) << 1) + xsum1;
        const int32_t dot2 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][2]) << 1) + xsum0;
        const int32_t dot3 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][3]) << 1) + xsum1;

        acc[nt][0] = fmaf(static_cast<float>(dot0), ws_lo * xs0, acc[nt][0]);
        acc[nt][1] = fmaf(static_cast<float>(dot1), ws_lo * xs1, acc[nt][1]);
        acc[nt][2] = fmaf(static_cast<float>(dot2), ws_hi * xs0, acc[nt][2]);
        acc[nt][3] = fmaf(static_cast<float>(dot3), ws_hi * xs1, acc[nt][3]);
    }
}

// Kernel 1: trellis_ih4_imma_m8_kernel
//   - Zero-SMEM, zero-barrier, zero-prepass Swap-AB m16n8k32 IMMA for M = 1..16.
//   - Direct-to-register double-buffered LDG.128 weight loads (no sh_w transpose).
//   - Exact group dot identity: sum((2*u - 255)*x) == 2*sum(s*x) + sum(x).

template <
    int SUBSPACE_DIM,
    int BITS,
    bool W_SCALES_FP16,
    int L_DEPTH,
    int N_TILES = 1,
    bool HAS_X_BIAS = false,
    int MIN_BLOCKS = (N_TILES == 1) ? 6 : 4>
__global__ void __launch_bounds__(IMMA_M8_BLOCK_THREADS, MIN_BLOCKS)
trellis_ih4_imma_m8_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ x_bias_ptr,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    const void* __restrict__ svh_ptr,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int split_k) {
    static_assert(SUBSPACE_DIM == 64 || SUBSPACE_DIM == 128,
                  "SUBSPACE_DIM must be 64 or 128");
    static_assert(BITS == 3 || BITS == 4, "BITS must be 3 or 4");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES must be 1 or 2");

    constexpr int TILE_ROWS = 256 / SUBSPACE_DIM;
    constexpr int U4_PER_TILE = 2 * BITS;
    constexpr int ACTIVE_W_LANES = 4 * U4_PER_TILE;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int padded_in_u32 = padded_in >> 2;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int warp_global =
        static_cast<int>(blockIdx.x) * IMMA_M8_WARPS_PER_BLOCK + w;
    const int row_base = warp_global * 16;
    const int p_base = row_base / TILE_ROWS;
    const bool warp_active = (row_base < out_features);

    const float w_scale_mul = 2.0f * mate_v3::v3_ldg_nc_f32(lut_f32);
    const uint32_t eff_depth =
        (L_DEPTH > 0) ? static_cast<uint32_t>(L_DEPTH)
                      : static_cast<uint32_t>(trellis_depth);
    const uint32_t m_bits = eff_depth - static_cast<uint32_t>(BITS);
    const uint32_t b_off_even = 32u - m_bits;
    const uint32_t shift_odd = 16u - m_bits;

    int g_start = 0;
    int g_end = n_groups;
    int sk = 0;
    if (split_k > 1) {
        sk = static_cast<int>(blockIdx.z);
        const int g_per = (n_groups + split_k - 1) / split_k;
        g_start = sk * g_per;
        g_end = g_start + g_per;
        if (g_end > n_groups) {
            g_end = n_groups;
        }
    }

    const int r_lo = row_base + group_id;
    const int r_hi = row_base + group_id + 8;
    const int t_lo = (SUBSPACE_DIM == 128) ? (group_id >> 1) : (group_id >> 2);
    const int t_hi = (SUBSPACE_DIM == 128) ? (t_lo + 4) : (t_lo + 2);
    const int t_half_lo = t_lo;
    const int t_half_hi = (SUBSPACE_DIM == 128) ? t_lo : t_hi;
    const int rr = (SUBSPACE_DIM == 128) ? (group_id & 1) : (group_id & 3);
    const int p_lo =
        (p_base + t_lo < total_blocks) ? (p_base + t_lo) : (total_blocks - 1);
    const int p_hi =
        (p_base + t_hi < total_blocks) ? (p_base + t_hi) : (total_blocks - 1);

    const int ld_t = (lane < ACTIVE_W_LANES) ? (lane / U4_PER_TILE) : 0;
    const int ld_u4 =
        (lane < ACTIVE_W_LANES) ? (lane - ld_t * U4_PER_TILE) : 0;
    const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
    const int p_ld_lo =
        (p_base + ld_t < total_blocks) ? (p_base + ld_t) : (total_blocks - 1);
    const uint4* w_ptr_lo =
        packed_u4 +
        (static_cast<int64_t>(p_ld_lo) * n_groups + g_start) * U4_PER_TILE +
        ld_u4;
    const int p_ld_hi = (SUBSPACE_DIM == 128)
        ? ((p_base + 4 + ld_t < total_blocks) ? (p_base + 4 + ld_t)
                                              : (total_blocks - 1))
        : 0;
    const uint4* w_ptr_hi = (SUBSPACE_DIM == 128)
        ? (packed_u4 +
           (static_cast<int64_t>(p_ld_hi) * n_groups + g_start) * U4_PER_TILE +
           ld_u4)
        : nullptr;

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    uint4 c_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 c_hi = make_uint4(0u, 0u, 0u, 0u);
    if (warp_active && g_start < g_end && lane < ACTIVE_W_LANES) {
        c_lo = mate_v3::v3_ldg_weight_na_u4(w_ptr_lo);
        if constexpr (SUBSPACE_DIM == 128) {
            c_hi = mate_v3::v3_ldg_weight_na_u4(w_ptr_hi);
        }
    }

    mate_v3::v3_pdl_wait_dependents();

    if (warp_active && g_start < g_end) {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_rot_i8);
        #pragma unroll 1
        for (int g = g_start; g < g_end; ++g) {
            uint4 next_lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 next_hi = make_uint4(0u, 0u, 0u, 0u);
            if (g + 1 < g_end && lane < ACTIVE_W_LANES) {
                w_ptr_lo += U4_PER_TILE;
                next_lo = mate_v3::v3_ldg_weight_na_u4(w_ptr_lo);
                if constexpr (SUBSPACE_DIM == 128) {
                    w_ptr_hi += U4_PER_TILE;
                    next_hi = mate_v3::v3_ldg_weight_na_u4(w_ptr_hi);
                }
            }
            imma_compute_group_step<
                SUBSPACE_DIM, BITS, W_SCALES_FP16, L_DEPTH, N_TILES, HAS_X_BIAS>(
                g,
                c_lo,
                c_hi,
                x_u32,
                x_scales,
                x_bias_ptr,
                tile_scales,
                batch_m,
                out_features,
                padded_in_u32,
                n_groups,
                group_id,
                tid_in_grp,
                r_lo,
                r_hi,
                p_lo,
                p_hi,
                t_half_lo,
                t_half_hi,
                rr,
                ih4_mult,
                b_off_even,
                shift_odd,
                eff_depth,
                w_scale_mul,
                x_scales_dtype_code,
                acc);
            c_lo = next_lo;
            if constexpr (SUBSPACE_DIM == 128) {
                c_hi = next_hi;
            }
        }
    }

    if (warp_active) {
        const int64_t out_stride_m = static_cast<int64_t>(out_features);
        const int64_t part_sk_off =
            (split_k > 1) ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

        if (r_lo < out_features) {
            const float svh_lo = (split_k == 1 && svh_ptr != nullptr)
                ? mate_v3::v3_to_f32_svh(svh_ptr, r_lo, svh_dtype_code)
                : 1.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                if (m0 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m0) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][0];
                    } else {
                        float v = acc[nt][0] * svh_lo;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (m1 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m1) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][1];
                    } else {
                        float v = acc[nt][1] * svh_lo;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
        }

        if (r_hi < out_features) {
            const float svh_hi = (split_k == 1 && svh_ptr != nullptr)
                ? mate_v3::v3_to_f32_svh(svh_ptr, r_hi, svh_dtype_code)
                : 1.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                if (m0 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m0) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][2];
                    } else {
                        float v = acc[nt][2] * svh_hi;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (m1 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m1) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][3];
                    } else {
                        float v = acc[nt][3] * svh_hi;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
        }
    }

    mate_v3::v3_pdl_trigger_launch_completion();
}

template <bool W_SCALES_FP16, int N_TILES>
__device__ __forceinline__ void imma_compute_group_step_b3_s64_pairlut(
    int g_cur,
    int g_u32_base,
    const uint32_t* sh_tile_lo,
    const uint32_t* sh_tile_hi,
    const uint16_t* sh_pair_lut,
    const uint32_t* x_u32,
    const void* x_scales,
    const void* tile_scales,
    int batch_m,
    int out_features,
    int padded_in_u32,
    int n_groups,
    int group_id,
    int tid_in_grp,
    int r_lo,
    int r_hi,
    int p_lo,
    int p_hi,
    int rr,
    float w_scale_mul,
    int x_scales_dtype_code,
    float (&acc)[N_TILES][4]) {
    const int64_t tile_idx_lo = static_cast<int64_t>(p_lo) * n_groups + g_cur;
    const int64_t tile_idx_hi = static_cast<int64_t>(p_hi) * n_groups + g_cur;
    const float ws_lo = (r_lo < out_features)
        ? (mate_v3::v3_ldg_tile_scale<W_SCALES_FP16>(tile_scales, tile_idx_lo) *
           w_scale_mul)
        : 0.0f;
    const float ws_hi = (r_hi < out_features)
        ? (mate_v3::v3_ldg_tile_scale<W_SCALES_FP16>(tile_scales, tile_idx_hi) *
           w_scale_mul)
        : 0.0f;

    int32_t tmp[N_TILES][4];
    int32_t xsum_acc[N_TILES];
    int32_t xsum_acc1[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tmp[nt][0] = 0;
        tmp[nt][1] = 0;
        tmp[nt][2] = 0;
        tmp[nt][3] = 0;
        xsum_acc[nt] = 0;
        xsum_acc1[nt] = 0;
    }

    const int g_u32_off = g_cur * 16;

    #pragma unroll
    for (int k_step = 0; k_step < 64; k_step += 32) {
        const int s = (rr * 64 + k_step) >> 5;

        uint32_t a0_r, a1_r, a2_r, a3_r;
        imma_smem_decode_row_b3_lut(
            sh_tile_lo, g_u32_base, s, tid_in_grp, sh_pair_lut, a0_r, a2_r);
        imma_smem_decode_row_b3_lut(
            sh_tile_hi, g_u32_base, s, tid_in_grp, sh_pair_lut, a1_r, a3_r);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int k0_u32 = g_u32_off + (k_step >> 2) + tid_in_grp;
        const int k16_u32 = k0_u32 + 4;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m_b = nt * IMMA_M8_TILE + group_id;
            uint32_t b0_r = 0u;
            uint32_t b1_r = 0u;
            if (m_b < batch_m) {
                const uint32_t* x_row =
                    x_u32 + static_cast<int64_t>(m_b) * padded_in_u32;
                b0_r = imma_ldg_act_u32(x_row + k0_u32);
                b1_r = imma_ldg_act_u32(x_row + k16_u32);
                xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, b0_r, xsum_acc[nt]);
                xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, b1_r, xsum_acc[nt]);
            }
            mate_v3::v3_mma_m16n8k32_s8(
                tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3],
                a0_r, a1_r, a2_r, a3_r,
                b0_r, b1_r,
                tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3]);
        }
#else
        #pragma unroll
        for (int src_t = 0; src_t < 4; ++src_t) {
            const int src_lane = group_id * 4 + src_t;
            const uint32_t w_lo_0 = __shfl_sync(0xFFFFFFFFu, a0_r, src_lane);
            const uint32_t w_hi_0 = __shfl_sync(0xFFFFFFFFu, a1_r, src_lane);
            const uint32_t w_lo_16 = __shfl_sync(0xFFFFFFFFu, a2_r, src_lane);
            const uint32_t w_hi_16 = __shfl_sync(0xFFFFFFFFu, a3_r, src_lane);
            const int w_col0 = g_u32_off + (k_step >> 2) + src_t;
            const int w_col16 = w_col0 + 4;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                uint32_t x0_0 = 0u;
                uint32_t x0_16 = 0u;
                if (m0 < batch_m) {
                    const uint32_t* x_row0 =
                        x_u32 + static_cast<int64_t>(m0) * padded_in_u32;
                    x0_0 = imma_ldg_act_u32(x_row0 + w_col0);
                    x0_16 = imma_ldg_act_u32(x_row0 + w_col16);
                    xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, x0_0, xsum_acc[nt]);
                    xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, x0_16, xsum_acc[nt]);
                }
                uint32_t x1_0 = 0u;
                uint32_t x1_16 = 0u;
                if (m1 < batch_m) {
                    const uint32_t* x_row1 =
                        x_u32 + static_cast<int64_t>(m1) * padded_in_u32;
                    x1_0 = imma_ldg_act_u32(x_row1 + w_col0);
                    x1_16 = imma_ldg_act_u32(x_row1 + w_col16);
                    xsum_acc1[nt] = imma_dp4a_u8s8(0x01010101u, x1_0, xsum_acc1[nt]);
                    xsum_acc1[nt] = imma_dp4a_u8s8(0x01010101u, x1_16, xsum_acc1[nt]);
                }
                tmp[nt][0] = mate_v3::v3_dp4a_s8(w_lo_0, x0_0, tmp[nt][0]);
                tmp[nt][0] = mate_v3::v3_dp4a_s8(w_lo_16, x0_16, tmp[nt][0]);
                tmp[nt][1] = mate_v3::v3_dp4a_s8(w_lo_0, x1_0, tmp[nt][1]);
                tmp[nt][1] = mate_v3::v3_dp4a_s8(w_lo_16, x1_16, tmp[nt][1]);
                tmp[nt][2] = mate_v3::v3_dp4a_s8(w_hi_0, x0_0, tmp[nt][2]);
                tmp[nt][2] = mate_v3::v3_dp4a_s8(w_hi_16, x0_16, tmp[nt][2]);
                tmp[nt][3] = mate_v3::v3_dp4a_s8(w_hi_0, x1_0, tmp[nt][3]);
                tmp[nt][3] = mate_v3::v3_dp4a_s8(w_hi_16, x1_16, tmp[nt][3]);
            }
        }
#endif
    }

    const float* x_scales_f32 =
        (x_scales_dtype_code == 0) ? reinterpret_cast<const float*>(x_scales) : nullptr;

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
        const int m1 = m0 + 1;
        const int64_t mg0 = static_cast<int64_t>(m0) * n_groups + g_cur;
        const int64_t mg1 = static_cast<int64_t>(m1) * n_groups + g_cur;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        int32_t xs_lane = xsum_acc[nt];
        xs_lane += __shfl_xor_sync(0xFFFFFFFFu, xs_lane, 1);
        xs_lane += __shfl_xor_sync(0xFFFFFFFFu, xs_lane, 2);
        const int32_t xsum0 = __shfl_sync(0xFFFFFFFFu, xs_lane, (2 * tid_in_grp) * 4);
        const int32_t xsum1 = __shfl_sync(0xFFFFFFFFu, xs_lane, (2 * tid_in_grp + 1) * 4);
        (void)xsum_acc1;
#else
        const int32_t xsum0 = xsum_acc[nt];
        const int32_t xsum1 = xsum_acc1[nt];
#endif
        const float xs0 = (m0 < batch_m)
            ? ((x_scales_f32 != nullptr)
                   ? mate_v3::v3_ldg_act_f32(x_scales_f32 + mg0)
                   : mate_v3::v3_load_typed(x_scales, mg0, x_scales_dtype_code))
            : 0.0f;
        const float xs1 = (m1 < batch_m)
            ? ((x_scales_f32 != nullptr)
                   ? mate_v3::v3_ldg_act_f32(x_scales_f32 + mg1)
                   : mate_v3::v3_load_typed(x_scales, mg1, x_scales_dtype_code))
            : 0.0f;

        const int32_t dot0 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][0]) << 1) + xsum0;
        const int32_t dot1 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][1]) << 1) + xsum1;
        const int32_t dot2 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][2]) << 1) + xsum0;
        const int32_t dot3 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][3]) << 1) + xsum1;

        acc[nt][0] = fmaf(static_cast<float>(dot0), ws_lo * xs0, acc[nt][0]);
        acc[nt][1] = fmaf(static_cast<float>(dot1), ws_lo * xs1, acc[nt][1]);
        acc[nt][2] = fmaf(static_cast<float>(dot2), ws_hi * xs0, acc[nt][2]);
        acc[nt][3] = fmaf(static_cast<float>(dot3), ws_hi * xs1, acc[nt][3]);
    }
}

// Kernel 1b: trellis_ih4_imma_b3_s64_pairlut_kernel
//   - Specialized BITS==3, SUBSPACE_DIM==64, L_DEPTH==10 Swap-AB IMMA.16832.
//   - 16 KB Pair-LUT (8192 x uint16_t) in SMEM replaces 15-op Poly-ALU decode
//     with two LDS.U16 lookups per 4-weight register.
//   - Coalesced 384-byte LDG.128 across 4 consecutive groups into padded
//     sh_w[4][4][100] eliminates 4x uncoalesced loads and 64 weight shuffles.

template <
    bool W_SCALES_FP16,
    int N_TILES,
    int MIN_BLOCKS = 4>
__global__ void __launch_bounds__(IMMA_M8_BLOCK_THREADS, MIN_BLOCKS)
trellis_ih4_imma_b3_s64_pairlut_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    const void* __restrict__ svh_ptr,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int split_k) {
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES must be 1 or 2");

    __shared__ uint16_t sh_pair_lut[8192];
    __shared__ alignas(16) uint32_t sh_w[IMMA_M8_WARPS_PER_BLOCK][4][100];

    const int tid = static_cast<int>(threadIdx.x);
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        const uint32_t idx =
            static_cast<uint32_t>(tid + i * IMMA_M8_BLOCK_THREADS);
        const uint32_t q0 = idx & 0x3FFu;
        const uint32_t q1 = (idx >> 3) & 0x3FFu;
        const uint32_t r0 = imma_dp4a_u8u8(
            q0 * ih4_mult, 0x40404040u, 0x00008080u);
        const uint32_t r1 = imma_dp4a_u8u8(
            q1 * ih4_mult, 0x40404040u, 0x00008080u);
        sh_pair_lut[idx] = static_cast<uint16_t>(__byte_perm(r0, r1, 0x3351u));
    }
    __syncthreads();

    constexpr int SUBSPACE_DIM = 64;
    constexpr int TILE_ROWS = 4;
    constexpr int U4_PER_TILE = 6;

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int padded_in_u32 = padded_in >> 2;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int warp_global =
        static_cast<int>(blockIdx.x) * IMMA_M8_WARPS_PER_BLOCK + w;
    const int row_base = warp_global * 16;
    const int p_base = row_base / TILE_ROWS;
    const bool warp_active = (row_base < out_features);

    const float w_scale_mul = 2.0f * mate_v3::v3_ldg_nc_f32(lut_f32);

    int g_start = 0;
    int g_end = n_groups;
    int sk = 0;
    if (split_k > 1) {
        sk = static_cast<int>(blockIdx.z);
        const int g_per = (n_groups + split_k - 1) / split_k;
        g_start = sk * g_per;
        g_end = g_start + g_per;
        if (g_end > n_groups) {
            g_end = n_groups;
        }
    }

    const int r_lo = row_base + group_id;
    const int r_hi = row_base + group_id + 8;
    const int t_lo = group_id >> 2;
    const int t_hi = t_lo + 2;
    const int rr = group_id & 3;
    const int p0 = (p_base + 0 < total_blocks) ? (p_base + 0) : (total_blocks - 1);
    const int p1 = (p_base + 1 < total_blocks) ? (p_base + 1) : (total_blocks - 1);
    const int p2 = (p_base + 2 < total_blocks) ? (p_base + 2) : (total_blocks - 1);
    const int p3 = (p_base + 3 < total_blocks) ? (p_base + 3) : (total_blocks - 1);
    const int p_lo = (t_lo == 0) ? p0 : p1;
    const int p_hi = (t_lo == 0) ? p2 : p3;

    const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
    const uint4* ptr0 =
        packed_u4 + (static_cast<int64_t>(p0) * n_groups + g_start) * U4_PER_TILE;
    const uint4* ptr1 =
        packed_u4 + (static_cast<int64_t>(p1) * n_groups + g_start) * U4_PER_TILE;
    const uint4* ptr2 =
        packed_u4 + (static_cast<int64_t>(p2) * n_groups + g_start) * U4_PER_TILE;
    const uint4* ptr3 =
        packed_u4 + (static_cast<int64_t>(p3) * n_groups + g_start) * U4_PER_TILE;

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    int g = g_start;
    if (warp_active && g + 3 < g_end) {
        if (lane < 24) {
            reinterpret_cast<uint4*>(sh_w[w][0])[lane] =
                mate_v3::v3_ldg_weight_na_u4(ptr0 + lane);
            reinterpret_cast<uint4*>(sh_w[w][1])[lane] =
                mate_v3::v3_ldg_weight_na_u4(ptr1 + lane);
            reinterpret_cast<uint4*>(sh_w[w][2])[lane] =
                mate_v3::v3_ldg_weight_na_u4(ptr2 + lane);
            reinterpret_cast<uint4*>(sh_w[w][3])[lane] =
                mate_v3::v3_ldg_weight_na_u4(ptr3 + lane);
        }
    }

    mate_v3::v3_pdl_wait_dependents();
    __syncwarp();

    if (warp_active && g_start < g_end) {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_rot_i8);
        const uint32_t* sh_tile_lo = sh_w[w][t_lo];
        const uint32_t* sh_tile_hi = sh_w[w][t_hi];

        #pragma unroll 1
        for (; g + 3 < g_end; g += 4) {
            const bool has_next4 = (g + 7 < g_end);
            uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 n2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 n3 = make_uint4(0u, 0u, 0u, 0u);
            if (has_next4 && lane < 24) {
                n0 = mate_v3::v3_ldg_weight_na_u4(ptr0 + 24 + lane);
                n1 = mate_v3::v3_ldg_weight_na_u4(ptr1 + 24 + lane);
                n2 = mate_v3::v3_ldg_weight_na_u4(ptr2 + 24 + lane);
                n3 = mate_v3::v3_ldg_weight_na_u4(ptr3 + 24 + lane);
            }

            #pragma unroll 1
            for (int g_loc = 0; g_loc < 4; ++g_loc) {
                imma_compute_group_step_b3_s64_pairlut<W_SCALES_FP16, N_TILES>(
                    g + g_loc,
                    g_loc * 24,
                    sh_tile_lo,
                    sh_tile_hi,
                    sh_pair_lut,
                    x_u32,
                    x_scales,
                    tile_scales,
                    batch_m,
                    out_features,
                    padded_in_u32,
                    n_groups,
                    group_id,
                    tid_in_grp,
                    r_lo,
                    r_hi,
                    p_lo,
                    p_hi,
                    rr,
                    w_scale_mul,
                    x_scales_dtype_code,
                    acc);
            }

            __syncwarp();
            if (has_next4) {
                if (lane < 24) {
                    reinterpret_cast<uint4*>(sh_w[w][0])[lane] = n0;
                    reinterpret_cast<uint4*>(sh_w[w][1])[lane] = n1;
                    reinterpret_cast<uint4*>(sh_w[w][2])[lane] = n2;
                    reinterpret_cast<uint4*>(sh_w[w][3])[lane] = n3;
                }
                __syncwarp();
            }
            ptr0 += 24;
            ptr1 += 24;
            ptr2 += 24;
            ptr3 += 24;
        }

        #pragma unroll 1
        for (; g < g_end; ++g) {
            if (lane < U4_PER_TILE) {
                reinterpret_cast<uint4*>(sh_w[w][0])[lane] =
                    mate_v3::v3_ldg_weight_na_u4(ptr0 + lane);
                reinterpret_cast<uint4*>(sh_w[w][1])[lane] =
                    mate_v3::v3_ldg_weight_na_u4(ptr1 + lane);
                reinterpret_cast<uint4*>(sh_w[w][2])[lane] =
                    mate_v3::v3_ldg_weight_na_u4(ptr2 + lane);
                reinterpret_cast<uint4*>(sh_w[w][3])[lane] =
                    mate_v3::v3_ldg_weight_na_u4(ptr3 + lane);
            }
            __syncwarp();

            imma_compute_group_step_b3_s64_pairlut<W_SCALES_FP16, N_TILES>(
                g,
                0,
                sh_tile_lo,
                sh_tile_hi,
                sh_pair_lut,
                x_u32,
                x_scales,
                tile_scales,
                batch_m,
                out_features,
                padded_in_u32,
                n_groups,
                group_id,
                tid_in_grp,
                r_lo,
                r_hi,
                p_lo,
                p_hi,
                rr,
                w_scale_mul,
                x_scales_dtype_code,
                acc);

            __syncwarp();
            ptr0 += U4_PER_TILE;
            ptr1 += U4_PER_TILE;
            ptr2 += U4_PER_TILE;
            ptr3 += U4_PER_TILE;
        }
    }

    if (warp_active) {
        const int64_t out_stride_m = static_cast<int64_t>(out_features);
        const int64_t part_sk_off =
            (split_k > 1) ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

        if (r_lo < out_features) {
            const float svh_lo = (split_k == 1 && svh_ptr != nullptr)
                ? mate_v3::v3_to_f32_svh(svh_ptr, r_lo, svh_dtype_code)
                : 1.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                if (m0 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m0) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][0];
                    } else {
                        float v = acc[nt][0] * svh_lo;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (m1 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m1) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][1];
                    } else {
                        float v = acc[nt][1] * svh_lo;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
        }

        if (r_hi < out_features) {
            const float svh_hi = (split_k == 1 && svh_ptr != nullptr)
                ? mate_v3::v3_to_f32_svh(svh_ptr, r_hi, svh_dtype_code)
                : 1.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                if (m0 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m0) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][2];
                    } else {
                        float v = acc[nt][2] * svh_hi;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (m1 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m1) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][3];
                    } else {
                        float v = acc[nt][3] * svh_hi;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
        }
    }

    mate_v3::v3_pdl_trigger_launch_completion();
}

__device__ __forceinline__ void imma_smem_decode_row_b3_alu(
    const uint32_t* sh_tile,
    int g_u32_base,
    int s,
    int tid_in_grp,
    uint32_t ih4_mult,
    uint32_t& a_k0,
    uint32_t& a_k16) {
    const int w0_off = g_u32_base + s * 3;
    const int prev_off = g_u32_base + ((s == 0) ? 23 : (s * 3 - 1));
    const uint32_t w0 = sh_tile[w0_off];
    const uint32_t w1 = sh_tile[w0_off + 1];
    const uint32_t prev_or_w2 =
        sh_tile[(tid_in_grp == 0) ? prev_off : (w0_off + 2)];

    uint32_t win0;
    uint32_t win16;
    if (tid_in_grp == 0) {
        win0 = mate_v3::v3_funnelshift_r(prev_or_w2, w0, 25u);
        win16 = w1 >> 9u;
    } else if (tid_in_grp == 1) {
        win0 = w0 >> 5u;
        win16 = mate_v3::v3_funnelshift_r(w1, prev_or_w2, 21u);
    } else if (tid_in_grp == 2) {
        win0 = mate_v3::v3_funnelshift_r(w0, w1, 17u);
        win16 = prev_or_w2 >> 1u;
    } else {
        win0 = mate_v3::v3_funnelshift_r(w0, w1, 29u);
        win16 = prev_or_w2 >> 13u;
    }
    a_k0 = imma_decode4_b3_s8(win0, ih4_mult);
    a_k16 = imma_decode4_b3_s8(win16, ih4_mult);
}

template <bool W_SCALES_FP16, int N_TILES, bool HAS_X_BIAS>
__device__ __forceinline__ void imma_compute_group_step_b3_s64_coal(
    int g_cur,
    int g_u32_base,
    const uint32_t* sh_tile_lo,
    const uint32_t* sh_tile_hi,
    const uint32_t* x_u32,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const void* tile_scales,
    int batch_m,
    int out_features,
    int padded_in_u32,
    int n_groups,
    int group_id,
    int tid_in_grp,
    int r_lo,
    int r_hi,
    int p_lo,
    int p_hi,
    int rr,
    uint32_t ih4_mult,
    float w_scale_mul,
    int x_scales_dtype_code,
    float (&acc)[N_TILES][4]) {
    const int64_t tile_idx_lo = static_cast<int64_t>(p_lo) * n_groups + g_cur;
    const int64_t tile_idx_hi = static_cast<int64_t>(p_hi) * n_groups + g_cur;
    const float ws_lo = (r_lo < out_features)
        ? (mate_v3::v3_ldg_tile_scale<W_SCALES_FP16>(tile_scales, tile_idx_lo) *
           w_scale_mul)
        : 0.0f;
    const float ws_hi = (r_hi < out_features)
        ? (mate_v3::v3_ldg_tile_scale<W_SCALES_FP16>(tile_scales, tile_idx_hi) *
           w_scale_mul)
        : 0.0f;

    int32_t tmp[N_TILES][4];
    int32_t xsum_acc[N_TILES];
    int32_t xsum_acc1[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tmp[nt][0] = 0;
        tmp[nt][1] = 0;
        tmp[nt][2] = 0;
        tmp[nt][3] = 0;
        if constexpr (!HAS_X_BIAS) {
            xsum_acc[nt] = 0;
            xsum_acc1[nt] = 0;
        }
    }

    const int g_u32_off = g_cur * 16;

    #pragma unroll
    for (int k_step = 0; k_step < 64; k_step += 32) {
        const int s = (rr * 64 + k_step) >> 5;

        uint32_t a0_r, a1_r, a2_r, a3_r;
        imma_smem_decode_row_b3_alu(
            sh_tile_lo, g_u32_base, s, tid_in_grp, ih4_mult, a0_r, a2_r);
        imma_smem_decode_row_b3_alu(
            sh_tile_hi, g_u32_base, s, tid_in_grp, ih4_mult, a1_r, a3_r);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int k0_u32 = g_u32_off + (k_step >> 2) + tid_in_grp;
        const int k16_u32 = k0_u32 + 4;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m_b = nt * IMMA_M8_TILE + group_id;
            uint32_t b0_r = 0u;
            uint32_t b1_r = 0u;
            if (m_b < batch_m) {
                const uint32_t* x_row =
                    x_u32 + static_cast<int64_t>(m_b) * padded_in_u32;
                b0_r = imma_ldg_act_u32(x_row + k0_u32);
                b1_r = imma_ldg_act_u32(x_row + k16_u32);
                if constexpr (!HAS_X_BIAS) {
                    xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, b0_r, xsum_acc[nt]);
                    xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, b1_r, xsum_acc[nt]);
                }
            }
            mate_v3::v3_mma_m16n8k32_s8(
                tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3],
                a0_r, a1_r, a2_r, a3_r,
                b0_r, b1_r,
                tmp[nt][0], tmp[nt][1], tmp[nt][2], tmp[nt][3]);
        }
#else
        #pragma unroll
        for (int src_t = 0; src_t < 4; ++src_t) {
            const int src_lane = group_id * 4 + src_t;
            const uint32_t w_lo_0 = __shfl_sync(0xFFFFFFFFu, a0_r, src_lane);
            const uint32_t w_hi_0 = __shfl_sync(0xFFFFFFFFu, a1_r, src_lane);
            const uint32_t w_lo_16 = __shfl_sync(0xFFFFFFFFu, a2_r, src_lane);
            const uint32_t w_hi_16 = __shfl_sync(0xFFFFFFFFu, a3_r, src_lane);
            const int w_col0 = g_u32_off + (k_step >> 2) + src_t;
            const int w_col16 = w_col0 + 4;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                uint32_t x0_0 = 0u;
                uint32_t x0_16 = 0u;
                if (m0 < batch_m) {
                    const uint32_t* x_row0 =
                        x_u32 + static_cast<int64_t>(m0) * padded_in_u32;
                    x0_0 = imma_ldg_act_u32(x_row0 + w_col0);
                    x0_16 = imma_ldg_act_u32(x_row0 + w_col16);
                    if constexpr (!HAS_X_BIAS) {
                        xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, x0_0, xsum_acc[nt]);
                        xsum_acc[nt] = imma_dp4a_u8s8(0x01010101u, x0_16, xsum_acc[nt]);
                    }
                }
                uint32_t x1_0 = 0u;
                uint32_t x1_16 = 0u;
                if (m1 < batch_m) {
                    const uint32_t* x_row1 =
                        x_u32 + static_cast<int64_t>(m1) * padded_in_u32;
                    x1_0 = imma_ldg_act_u32(x_row1 + w_col0);
                    x1_16 = imma_ldg_act_u32(x_row1 + w_col16);
                    if constexpr (!HAS_X_BIAS) {
                        xsum_acc1[nt] = imma_dp4a_u8s8(0x01010101u, x1_0, xsum_acc1[nt]);
                        xsum_acc1[nt] = imma_dp4a_u8s8(0x01010101u, x1_16, xsum_acc1[nt]);
                    }
                }
                tmp[nt][0] = mate_v3::v3_dp4a_s8(w_lo_0, x0_0, tmp[nt][0]);
                tmp[nt][0] = mate_v3::v3_dp4a_s8(w_lo_16, x0_16, tmp[nt][0]);
                tmp[nt][1] = mate_v3::v3_dp4a_s8(w_lo_0, x1_0, tmp[nt][1]);
                tmp[nt][1] = mate_v3::v3_dp4a_s8(w_lo_16, x1_16, tmp[nt][1]);
                tmp[nt][2] = mate_v3::v3_dp4a_s8(w_hi_0, x0_0, tmp[nt][2]);
                tmp[nt][2] = mate_v3::v3_dp4a_s8(w_hi_16, x0_16, tmp[nt][2]);
                tmp[nt][3] = mate_v3::v3_dp4a_s8(w_hi_0, x1_0, tmp[nt][3]);
                tmp[nt][3] = mate_v3::v3_dp4a_s8(w_hi_16, x1_16, tmp[nt][3]);
            }
        }
#endif
    }

    const float* x_scales_f32 =
        (x_scales_dtype_code == 0) ? reinterpret_cast<const float*>(x_scales) : nullptr;

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
        const int m1 = m0 + 1;
        const int64_t mg0 = static_cast<int64_t>(m0) * n_groups + g_cur;
        const int64_t mg1 = static_cast<int64_t>(m1) * n_groups + g_cur;
        int32_t xsum0 = 0;
        int32_t xsum1 = 0;
        if constexpr (HAS_X_BIAS) {
            if (m0 < batch_m) {
                xsum0 = imma_xsum_from_xbias(mate_v3::v3_ldg_act_i32(x_bias_ptr + mg0));
            }
            if (m1 < batch_m) {
                xsum1 = imma_xsum_from_xbias(mate_v3::v3_ldg_act_i32(x_bias_ptr + mg1));
            }
            (void)xsum_acc;
            (void)xsum_acc1;
        } else {
            (void)x_bias_ptr;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            int32_t xs_lane = xsum_acc[nt];
            xs_lane += __shfl_xor_sync(0xFFFFFFFFu, xs_lane, 1);
            xs_lane += __shfl_xor_sync(0xFFFFFFFFu, xs_lane, 2);
            xsum0 = __shfl_sync(0xFFFFFFFFu, xs_lane, (2 * tid_in_grp) * 4);
            xsum1 = __shfl_sync(0xFFFFFFFFu, xs_lane, (2 * tid_in_grp + 1) * 4);
            (void)xsum_acc1;
#else
            xsum0 = xsum_acc[nt];
            xsum1 = xsum_acc1[nt];
#endif
        }
        const float xs0 = (m0 < batch_m)
            ? ((x_scales_f32 != nullptr)
                   ? mate_v3::v3_ldg_act_f32(x_scales_f32 + mg0)
                   : mate_v3::v3_load_typed(x_scales, mg0, x_scales_dtype_code))
            : 0.0f;
        const float xs1 = (m1 < batch_m)
            ? ((x_scales_f32 != nullptr)
                   ? mate_v3::v3_ldg_act_f32(x_scales_f32 + mg1)
                   : mate_v3::v3_load_typed(x_scales, mg1, x_scales_dtype_code))
            : 0.0f;

        const int32_t dot0 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][0]) << 1) + xsum0;
        const int32_t dot1 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][1]) << 1) + xsum1;
        const int32_t dot2 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][2]) << 1) + xsum0;
        const int32_t dot3 =
            static_cast<int32_t>(static_cast<uint32_t>(tmp[nt][3]) << 1) + xsum1;

        acc[nt][0] = fmaf(static_cast<float>(dot0), ws_lo * xs0, acc[nt][0]);
        acc[nt][1] = fmaf(static_cast<float>(dot1), ws_lo * xs1, acc[nt][1]);
        acc[nt][2] = fmaf(static_cast<float>(dot2), ws_hi * xs0, acc[nt][2]);
        acc[nt][3] = fmaf(static_cast<float>(dot3), ws_hi * xs1, acc[nt][3]);
    }
}

// Kernel 1c: trellis_ih4_imma_b3_s64_coal_kernel
//   - Specialized BITS==3, SUBSPACE_DIM==64, L_DEPTH==10 Swap-AB IMMA.16832.
//   - Only 6.4 KB warp-private sh_w[4][4][100] (no Pair-LUT, no __syncthreads):
//     100% coalesced 384-byte LDG.128 across 4 groups with zero weight shuffles,
//     paired with pure Poly-ALU imma_decode4_b3_s8 and optional free x_bias.

template <
    bool W_SCALES_FP16,
    int N_TILES,
    bool HAS_X_BIAS,
    int MIN_BLOCKS = (N_TILES == 1 ? 6 : 4)>
__global__ void __launch_bounds__(IMMA_M8_BLOCK_THREADS, MIN_BLOCKS)
trellis_ih4_imma_b3_s64_coal_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ x_bias_ptr,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    const void* __restrict__ svh_ptr,
    void* __restrict__ y_out,
    float* __restrict__ partials,
    int batch_m,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int split_k) {
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES must be 1 or 2");

    __shared__ alignas(16) uint32_t sh_w[IMMA_M8_WARPS_PER_BLOCK][4][100];

    constexpr int SUBSPACE_DIM = 64;
    constexpr int TILE_ROWS = 4;
    constexpr int U4_PER_TILE = 6;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int padded_in_u32 = padded_in >> 2;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const int warp_global =
        static_cast<int>(blockIdx.x) * IMMA_M8_WARPS_PER_BLOCK + w;
    const int row_base = warp_global * 16;
    const int p_base = row_base / TILE_ROWS;
    const bool warp_active = (row_base < out_features);

    const float w_scale_mul = 2.0f * mate_v3::v3_ldg_nc_f32(lut_f32);

    int g_start = 0;
    int g_end = n_groups;
    int sk = 0;
    if (split_k > 1) {
        sk = static_cast<int>(blockIdx.z);
        const int g_per = (n_groups + split_k - 1) / split_k;
        g_start = sk * g_per;
        g_end = g_start + g_per;
        if (g_end > n_groups) {
            g_end = n_groups;
        }
    }

    const int r_lo = row_base + group_id;
    const int r_hi = row_base + group_id + 8;
    const int t_lo = group_id >> 2;
    const int t_hi = t_lo + 2;
    const int rr = group_id & 3;
    const int p0 = (p_base + 0 < total_blocks) ? (p_base + 0) : (total_blocks - 1);
    const int p1 = (p_base + 1 < total_blocks) ? (p_base + 1) : (total_blocks - 1);
    const int p2 = (p_base + 2 < total_blocks) ? (p_base + 2) : (total_blocks - 1);
    const int p3 = (p_base + 3 < total_blocks) ? (p_base + 3) : (total_blocks - 1);
    const int p_lo = (t_lo == 0) ? p0 : p1;
    const int p_hi = (t_lo == 0) ? p2 : p3;

    const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
    const uint4* ptr0 =
        packed_u4 + (static_cast<int64_t>(p0) * n_groups + g_start) * U4_PER_TILE;
    const uint4* ptr1 =
        packed_u4 + (static_cast<int64_t>(p1) * n_groups + g_start) * U4_PER_TILE;
    const uint4* ptr2 =
        packed_u4 + (static_cast<int64_t>(p2) * n_groups + g_start) * U4_PER_TILE;
    const uint4* ptr3 =
        packed_u4 + (static_cast<int64_t>(p3) * n_groups + g_start) * U4_PER_TILE;

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    int g = g_start;
    if (warp_active && g + 3 < g_end) {
        if (lane < 24) {
            reinterpret_cast<uint4*>(sh_w[w][0])[lane] =
                mate_v3::v3_ldg_weight_na_u4(ptr0 + lane);
            reinterpret_cast<uint4*>(sh_w[w][1])[lane] =
                mate_v3::v3_ldg_weight_na_u4(ptr1 + lane);
            reinterpret_cast<uint4*>(sh_w[w][2])[lane] =
                mate_v3::v3_ldg_weight_na_u4(ptr2 + lane);
            reinterpret_cast<uint4*>(sh_w[w][3])[lane] =
                mate_v3::v3_ldg_weight_na_u4(ptr3 + lane);
        }
    }

    mate_v3::v3_pdl_wait_dependents();
    __syncwarp();

    if (warp_active && g_start < g_end) {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_rot_i8);
        const uint32_t* sh_tile_lo = sh_w[w][t_lo];
        const uint32_t* sh_tile_hi = sh_w[w][t_hi];

        #pragma unroll 1
        for (; g + 3 < g_end; g += 4) {
            const bool has_next4 = (g + 7 < g_end);
            uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 n2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 n3 = make_uint4(0u, 0u, 0u, 0u);
            if (has_next4 && lane < 24) {
                n0 = mate_v3::v3_ldg_weight_na_u4(ptr0 + 24 + lane);
                n1 = mate_v3::v3_ldg_weight_na_u4(ptr1 + 24 + lane);
                n2 = mate_v3::v3_ldg_weight_na_u4(ptr2 + 24 + lane);
                n3 = mate_v3::v3_ldg_weight_na_u4(ptr3 + 24 + lane);
            }

            #pragma unroll 1
            for (int g_loc = 0; g_loc < 4; ++g_loc) {
                imma_compute_group_step_b3_s64_coal<
                    W_SCALES_FP16, N_TILES, HAS_X_BIAS>(
                    g + g_loc,
                    g_loc * 24,
                    sh_tile_lo,
                    sh_tile_hi,
                    x_u32,
                    x_scales,
                    x_bias_ptr,
                    tile_scales,
                    batch_m,
                    out_features,
                    padded_in_u32,
                    n_groups,
                    group_id,
                    tid_in_grp,
                    r_lo,
                    r_hi,
                    p_lo,
                    p_hi,
                    rr,
                    ih4_mult,
                    w_scale_mul,
                    x_scales_dtype_code,
                    acc);
            }

            __syncwarp();
            if (has_next4) {
                if (lane < 24) {
                    reinterpret_cast<uint4*>(sh_w[w][0])[lane] = n0;
                    reinterpret_cast<uint4*>(sh_w[w][1])[lane] = n1;
                    reinterpret_cast<uint4*>(sh_w[w][2])[lane] = n2;
                    reinterpret_cast<uint4*>(sh_w[w][3])[lane] = n3;
                }
                __syncwarp();
            }
            ptr0 += 24;
            ptr1 += 24;
            ptr2 += 24;
            ptr3 += 24;
        }

        #pragma unroll 1
        for (; g < g_end; ++g) {
            if (lane < U4_PER_TILE) {
                reinterpret_cast<uint4*>(sh_w[w][0])[lane] =
                    mate_v3::v3_ldg_weight_na_u4(ptr0 + lane);
                reinterpret_cast<uint4*>(sh_w[w][1])[lane] =
                    mate_v3::v3_ldg_weight_na_u4(ptr1 + lane);
                reinterpret_cast<uint4*>(sh_w[w][2])[lane] =
                    mate_v3::v3_ldg_weight_na_u4(ptr2 + lane);
                reinterpret_cast<uint4*>(sh_w[w][3])[lane] =
                    mate_v3::v3_ldg_weight_na_u4(ptr3 + lane);
            }
            __syncwarp();

            imma_compute_group_step_b3_s64_coal<
                W_SCALES_FP16, N_TILES, HAS_X_BIAS>(
                g,
                0,
                sh_tile_lo,
                sh_tile_hi,
                x_u32,
                x_scales,
                x_bias_ptr,
                tile_scales,
                batch_m,
                out_features,
                padded_in_u32,
                n_groups,
                group_id,
                tid_in_grp,
                r_lo,
                r_hi,
                p_lo,
                p_hi,
                rr,
                ih4_mult,
                w_scale_mul,
                x_scales_dtype_code,
                acc);

            __syncwarp();
            ptr0 += U4_PER_TILE;
            ptr1 += U4_PER_TILE;
            ptr2 += U4_PER_TILE;
            ptr3 += U4_PER_TILE;
        }
    }

    if (warp_active) {
        const int64_t out_stride_m = static_cast<int64_t>(out_features);
        const int64_t part_sk_off =
            (split_k > 1) ? (static_cast<int64_t>(sk) * batch_m * out_stride_m) : 0;

        if (r_lo < out_features) {
            const float svh_lo = (split_k == 1 && svh_ptr != nullptr)
                ? mate_v3::v3_to_f32_svh(svh_ptr, r_lo, svh_dtype_code)
                : 1.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                if (m0 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m0) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][0];
                    } else {
                        float v = acc[nt][0] * svh_lo;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (m1 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m1) * out_stride_m + r_lo;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][1];
                    } else {
                        float v = acc[nt][1] * svh_lo;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
        }

        if (r_hi < out_features) {
            const float svh_hi = (split_k == 1 && svh_ptr != nullptr)
                ? mate_v3::v3_to_f32_svh(svh_ptr, r_hi, svh_dtype_code)
                : 1.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
                const int m1 = m0 + 1;
                if (m0 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m0) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][2];
                    } else {
                        float v = acc[nt][2] * svh_hi;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
                if (m1 < batch_m) {
                    const int64_t idx =
                        static_cast<int64_t>(m1) * out_stride_m + r_hi;
                    if (split_k > 1) {
                        partials[part_sk_off + idx] = acc[nt][3];
                    } else {
                        float v = acc[nt][3] * svh_hi;
                        if (residual_ptr != nullptr) {
                            v += mate_v3::v3_load_typed(
                                residual_ptr, idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(y_out, idx, v, out_dtype_code);
                    }
                }
            }
        }
    }

    mate_v3::v3_pdl_trigger_launch_completion();
}

template <
    int SUBSPACE_DIM,
    int BITS,
    bool W_SCALES_FP16,
    int L_DEPTH,
    int N_TILES,
    bool HAS_X_BIAS>
static inline void imma_prefer_l1_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_ih4_imma_m8_kernel<
                    SUBSPACE_DIM, BITS, W_SCALES_FP16, L_DEPTH, N_TILES, HAS_X_BIAS>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                0);
            cudaGetLastError();
            configured = true;
        }
    }
}

template <bool W_SCALES_FP16, int N_TILES>
static inline void imma_pairlut_prefer_smem_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_ih4_imma_b3_s64_pairlut_kernel<W_SCALES_FP16, N_TILES>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100);
            cudaGetLastError();
            configured = true;
        }
    }
}

template <bool W_SCALES_FP16, int N_TILES, bool HAS_X_BIAS, int MIN_BLOCKS>
static inline void imma_coal_prefer_smem_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_ih4_imma_b3_s64_coal_kernel<
                    W_SCALES_FP16, N_TILES, HAS_X_BIAS, MIN_BLOCKS>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                50);
            cudaGetLastError();
            configured = true;
        }
    }
}

static inline bool imma_pairlut_enabled() {
    const char* env = std::getenv("MATE_IMMA_PAIRLUT");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static inline bool imma_coal_enabled() {
    const char* env = std::getenv("MATE_IMMA_COAL");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static inline bool imma_streamk_enabled() {
    const char* env = std::getenv("MATE_IMMA_STREAMK");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    return true;
}

static constexpr int IMMA_STREAMK_NUM_SLOTS = 2;

// Persistent per-device double-buffered Stream-K IMMA scratch workspace:
//   - Allocated once (floor 2048 quads = 4 MB fp32 accum + 16 KB int32 counters)
//     and grown on demand outside CUDA Graph capture (zero per-call alloc).
//   - Two alternating slots keep adjacent PDL-overlapped launches race-free.
//   - Every boundary tile-quad resets its own accum floats and int32 counter via atomicExch.
struct ImmaStreamKWorkspace {
    torch::Tensor accum;
    torch::Tensor count;
    std::vector<torch::Tensor> retired;
    int64_t cap_quads = 0;
};

struct ImmaStreamKWorkspacePtrs {
    float* accum = nullptr;
    int32_t* count = nullptr;
    int64_t accum_slot_stride = 0;
    int64_t count_slot_stride = 0;
};

static inline int imma_next_streamk_slot() {
    static std::atomic<uint32_t> s_slot{0};
    return static_cast<int>(s_slot.fetch_add(1u, std::memory_order_relaxed) & 1u);
}

static inline ImmaStreamKWorkspacePtrs imma_get_streamk_workspace(
    int dev_idx,
    int64_t req_quads,
    cudaStream_t stream) {
    static std::mutex ws_mu;
    static std::unordered_map<int, ImmaStreamKWorkspace> ws_map;
    if (dev_idx < 0) {
        cudaGetDevice(&dev_idx);
    }
    std::lock_guard<std::mutex> lock(ws_mu);
    auto& ws = ws_map[dev_idx];
    if (req_quads <= ws.cap_quads) {
        ImmaStreamKWorkspacePtrs ptrs;
        ptrs.accum = ws.accum.data_ptr<float>();
        ptrs.count = ws.count.data_ptr<int32_t>();
        ptrs.accum_slot_stride = ws.cap_quads * 256LL;
        ptrs.count_slot_stride = ws.cap_quads;
        return ptrs;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||
        cap != cudaStreamCaptureStatusNone) {
        return ImmaStreamKWorkspacePtrs{};
    }
    int64_t new_quads = (ws.cap_quads > 0) ? ws.cap_quads : 4096LL;
    while (new_quads < req_quads) {
        new_quads = (new_quads < (1LL << 30)) ? (new_quads * 2LL) : req_quads;
    }
    if (ws.accum.defined()) {
        ws.retired.push_back(ws.accum);
    }
    if (ws.count.defined()) {
        ws.retired.push_back(ws.count);
    }
    auto dev_opts = torch::TensorOptions().device(
        torch::kCUDA, static_cast<c10::DeviceIndex>(dev_idx));
    ws.accum = torch::zeros(
        {IMMA_STREAMK_NUM_SLOTS, new_quads * 256LL}, dev_opts.dtype(torch::kFloat32));
    ws.count = torch::zeros(
        {IMMA_STREAMK_NUM_SLOTS, new_quads}, dev_opts.dtype(torch::kInt32));
    ws.cap_quads = new_quads;

    ImmaStreamKWorkspacePtrs ptrs;
    ptrs.accum = ws.accum.data_ptr<float>();
    ptrs.count = ws.count.data_ptr<int32_t>();
    ptrs.accum_slot_stride = ws.cap_quads * 256LL;
    ptrs.count_slot_stride = ws.cap_quads;
    return ptrs;
}

// Kernel 1d: trellis_ih4_imma_streamk_b3_s64_kernel
//   - Stream-K 384-byte contiguous coalesced LDG.128 + Swap-AB m16n8k32 IMMA
//     for 3-bit L=10 subspace_dim=64, M=2..16 (zero split-K reduce kernel).
//   - 1 CTA (128 threads = 4 warps) cooperates on 1 tile-quad (4 tiles = 16 rows):
//       * Warp w loads 4 consecutive K-groups (24 uint4s = 384 B contiguous) of tile p0+w
//         into ping-pong SMEM sh.w[buf][w][0..23] with register double-buffered prefetch.
//       * After 1 __syncthreads() per 4 K-groups, warp w transposes and computes group g+w
//         across all 4 tiles via imma_compute_group_step<64, 3, ..., 10, N_TILES, HAS_X_BIAS>.
//       * Stride 30 (= 24 + 6 = 6 mod 8) eliminates all SMEM bank conflicts on both
//         STS.128 writes and transposed LDS.128 reads (3,844 B at N_TILES=1, 4,356 B at N_TILES=2).
template <
    bool W_SCALES_FP16,
    int N_TILES = 1,
    bool HAS_X_BIAS = false,
    int MIN_BLOCKS = (N_TILES == 1) ? 6 : 4>
__global__ void __launch_bounds__(IMMA_M8_BLOCK_THREADS, MIN_BLOCKS)
trellis_ih4_imma_streamk_b3_s64_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ x_bias_ptr,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    const void* __restrict__ svh_ptr,
    void* __restrict__ y_out,
    float* __restrict__ streamk_accum,
    int32_t* __restrict__ streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES must be 1 or 2");

    constexpr int SUBSPACE_DIM = 64;
    constexpr int TILE_ROWS = 4;
    constexpr int U4_PER_TILE = 6;
    constexpr int M_CAP = N_TILES * IMMA_M8_TILE;

    // Pad red inner stride to 17 floats to avoid SMEM bank conflicts and keep <= 4.35 KB at M=16.
    __shared__ __align__(16) union {
        uint4 w[2][4][30];
        float red[4][M_CAP][17];
    } sh;
    __shared__ int sh_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t num_ctas = static_cast<int64_t>(gridDim.x);
    const int64_t cta_id = static_cast<int64_t>(blockIdx.x);
    const int64_t total_units =
        static_cast<int64_t>(total_quads) * static_cast<int64_t>(units_per_quad);
    const int u0 = static_cast<int>((total_units * cta_id) / num_ctas);
    const int u1 = static_cast<int>((total_units * (cta_id + 1)) / num_ctas);
    if (u0 >= u1) {
        mate_v3::v3_pdl_wait_dependents();
        mate_v3::v3_pdl_trigger_launch_completion();
        return;
    }

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int padded_in_u32 = padded_in >> 2;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const float w_scale_mul = 2.0f * mate_v3::v3_ldg_nc_f32(lut_f32);

    const int t_lo = group_id >> 2;
    const int t_hi = t_lo + 2;
    const int rr = group_id & 3;
    const int ld_t = (lane < 24) ? (lane / U4_PER_TILE) : 0;
    const int ld_u4 = (lane < 24) ? (lane - ld_t * U4_PER_TILE) : 0;

    const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_rot_i8);
    const int64_t out_stride_m = static_cast<int64_t>(out_features);

    int q_idx = u0 / units_per_quad;
    int quad_u0 = q_idx * units_per_quad;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int u = u0; u < u1; ) {
        const int quad_u1 = quad_u0 + units_per_quad;
        const int seg_u1 = (u1 < quad_u1) ? u1 : quad_u1;
        const int g_start = (u - quad_u0) * 4;
        int g_end = (seg_u1 - quad_u0) * 4;
        if (g_end > n_groups) {
            g_end = n_groups;
        }

        const int row_base = q_idx * 16;
        const int p_base = q_idx * 4;
        const int r_lo = row_base + group_id;
        const int r_hi = row_base + group_id + 8;
        const int p_lo =
            (p_base + t_lo < total_blocks) ? (p_base + t_lo) : (total_blocks - 1);
        const int p_hi =
            (p_base + t_hi < total_blocks) ? (p_base + t_hi) : (total_blocks - 1);
        const int p_w =
            (p_base + w < total_blocks) ? (p_base + w) : (total_blocks - 1);

        const uint4* ptr_w =
            packed_u4 + (static_cast<int64_t>(p_w) * n_groups + g_start) * U4_PER_TILE;

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        const int rem0 = g_end - g_start;
        const int lim0 = (rem0 >= 4) ? 24 : (rem0 * U4_PER_TILE);
        uint4 c_cur = (lane < lim0)
            ? mate_v3::v3_ldg_weight_na_u4(ptr_w + lane)
            : make_uint4(0u, 0u, 0u, 0u);

        if (!pdl_synced) {
            mate_v3::v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        int buf_idx = 0;
        #pragma unroll 1
        for (int g = g_start; g < g_end; g += 4) {
            if (lane < 24) {
                sh.w[buf_idx][w][lane] = c_cur;
            }
            uint4 c_next = make_uint4(0u, 0u, 0u, 0u);
            const int g_next = g + 4;
            if (g_next < g_end) {
                const int rem_next = g_end - g_next;
                const int lim_next = (rem_next >= 4) ? 24 : (rem_next * U4_PER_TILE);
                if (lane < lim_next) {
                    c_next = mate_v3::v3_ldg_weight_na_u4(ptr_w + 24 + lane);
                }
            }
            __syncthreads();

            const int g_w = g + w;
            if (g_w < g_end) {
                const uint4 grp_c = (lane < 24)
                    ? sh.w[buf_idx][ld_t][w * U4_PER_TILE + ld_u4]
                    : make_uint4(0u, 0u, 0u, 0u);
                imma_compute_group_step<
                    64, 3, W_SCALES_FP16, 10, N_TILES, HAS_X_BIAS>(
                    g_w,
                    grp_c,
                    grp_c,
                    x_u32,
                    x_scales,
                    x_bias_ptr,
                    tile_scales,
                    batch_m,
                    out_features,
                    padded_in_u32,
                    n_groups,
                    group_id,
                    tid_in_grp,
                    r_lo,
                    r_hi,
                    p_lo,
                    p_hi,
                    t_lo,
                    t_hi,
                    rr,
                    ih4_mult,
                    0u,
                    0u,
                    10u,
                    w_scale_mul,
                    x_scales_dtype_code,
                    acc);
            }

            c_cur = c_next;
            ptr_w += 24;
            buf_idx ^= 1;
        }

        // Wait for all warps to finish reading sh.w before aliasing sh.red.
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
            sh.red[w][m0][group_id] = acc[nt][0];
            sh.red[w][m0 + 1][group_id] = acc[nt][1];
            sh.red[w][m0][group_id + 8] = acc[nt][2];
            sh.red[w][m0 + 1][group_id + 8] = acc[nt][3];
        }
        __syncthreads();

        // Coalesced epilogue: 16 consecutive threads handle 16 contiguous rows for each m_loc.
        const bool is_full_quad = (u == quad_u0) && (seg_u1 == quad_u1);
        if (is_full_quad) {
            #pragma unroll
            for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                const int r_loc = e & 15;
                const int m_loc = e >> 4;
                const int row = row_base + r_loc;
                if (row < out_features && m_loc < batch_m) {
                    float tot = sh.red[0][m_loc][r_loc] +
                                sh.red[1][m_loc][r_loc] +
                                sh.red[2][m_loc][r_loc] +
                                sh.red[3][m_loc][r_loc];
                    if (svh_ptr != nullptr) {
                        tot *= mate_v3::v3_to_f32_svh(svh_ptr, row, svh_dtype_code);
                    }
                    const int64_t out_idx =
                        static_cast<int64_t>(m_loc) * out_stride_m + row;
                    if (residual_ptr != nullptr) {
                        tot += mate_v3::v3_load_typed(
                            residual_ptr, out_idx, res_dtype_code);
                    }
                    mate_v3::v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                }
            }
        } else {
            const int64_t first_cta =
                (num_ctas * (static_cast<int64_t>(quad_u0) + 1) - 1) / total_units;
            const int64_t last_cta =
                (num_ctas * static_cast<int64_t>(quad_u1) - 1) / total_units;
            const int expected_parts = static_cast<int>(last_cta - first_cta + 1);
            float* quad_slot =
                streamk_accum + static_cast<int64_t>(q_idx) * (16 * M_CAP);

            #pragma unroll
            for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                const int r_loc = e & 15;
                const int m_loc = e >> 4;
                const int row = row_base + r_loc;
                if (row < out_features && m_loc < batch_m) {
                    const float tot = sh.red[0][m_loc][r_loc] +
                                      sh.red[1][m_loc][r_loc] +
                                      sh.red[2][m_loc][r_loc] +
                                      sh.red[3][m_loc][r_loc];
                    atomicAdd(quad_slot + e, tot);
                }
            }
            __threadfence();
            __syncthreads();

            if (tid == 0) {
                const int prev = atomicAdd(&streamk_count[q_idx], 1);
                const int last = (prev == expected_parts - 1) ? 1 : 0;
                if (last) {
                    atomicExch(&streamk_count[q_idx], 0);
                }
                sh_is_last = last;
            }
            __syncthreads();

            if (sh_is_last) {
                #pragma unroll
                for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                    const int r_loc = e & 15;
                    const int m_loc = e >> 4;
                    const int row = row_base + r_loc;
                    if (row < out_features && m_loc < batch_m) {
                        float tot = atomicExch(quad_slot + e, 0.0f);
                        if (svh_ptr != nullptr) {
                            tot *= mate_v3::v3_to_f32_svh(
                                svh_ptr, row, svh_dtype_code);
                        }
                        const int64_t out_idx =
                            static_cast<int64_t>(m_loc) * out_stride_m + row;
                        if (residual_ptr != nullptr) {
                            tot += mate_v3::v3_load_typed(
                                residual_ptr, out_idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(
                            y_out, out_idx, tot, out_dtype_code);
                    }
                }
            }
        }

        u = seg_u1;
        ++q_idx;
        quad_u0 = quad_u1;
        if (u < u1) {
            __syncthreads();
        }
    }

    if (!pdl_synced) {
        mate_v3::v3_pdl_wait_dependents();
    }
    mate_v3::v3_pdl_trigger_launch_completion();
}

template <bool W_SCALES_FP16, int N_TILES, bool HAS_X_BIAS, int MIN_BLOCKS>
static inline void imma_streamk_prefer_l1_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_ih4_imma_streamk_b3_s64_kernel<
                    W_SCALES_FP16, N_TILES, HAS_X_BIAS, MIN_BLOCKS>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                25);
            cudaGetLastError();
            configured = true;
        }
    }
}

template <bool W_SCALES_FP16, int N_TILES>
static inline void launch_imma_streamk_b3_s64_xbias(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* streamk_accum,
    int32_t* streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    constexpr int SK_MIN_BLOCKS = (N_TILES == 1) ? 6 : 4;
    const dim3 block(IMMA_M8_BLOCK_THREADS);
    if (x_bias_ptr != nullptr) {
        imma_streamk_prefer_l1_carveout_once<
            W_SCALES_FP16, N_TILES, true, SK_MIN_BLOCKS>(stream);
        mate_v3::v3_launch_pdl(
            trellis_ih4_imma_streamk_b3_s64_kernel<
                W_SCALES_FP16, N_TILES, true, SK_MIN_BLOCKS>,
            grid, block, 0, stream, use_pdl,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else {
        imma_streamk_prefer_l1_carveout_once<
            W_SCALES_FP16, N_TILES, false, SK_MIN_BLOCKS>(stream);
        mate_v3::v3_launch_pdl(
            trellis_ih4_imma_streamk_b3_s64_kernel<
                W_SCALES_FP16, N_TILES, false, SK_MIN_BLOCKS>,
            grid, block, 0, stream, use_pdl,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    }
}

template <bool W_SCALES_FP16>
static inline void dispatch_imma_streamk_b3_s64(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* streamk_accum,
    int32_t* streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    if (batch_m <= 8) {
        launch_imma_streamk_b3_s64_xbias<W_SCALES_FP16, 1>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else {
        launch_imma_streamk_b3_s64_xbias<W_SCALES_FP16, 2>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    }
}

// Kernel 1e: trellis_ih4_imma_streamk_b4_s64_kernel
//   - Stream-K 512-byte contiguous coalesced LDG.128 (32/32 active lanes) + Swap-AB IMMA
//     for 4-bit L<=12 subspace_dim=64, M=2..16 (zero split-K reduce kernel).
//   - Stride 34 (= 2 mod 8) eliminates SMEM bank conflicts on STS.128 and LDS.128 (4,352 B).
template <
    bool W_SCALES_FP16,
    int L_DEPTH,
    int N_TILES = 1,
    bool HAS_X_BIAS = false,
    int MIN_BLOCKS = (N_TILES == 1) ? 6 : 4>
__global__ void __launch_bounds__(IMMA_M8_BLOCK_THREADS, MIN_BLOCKS)
trellis_ih4_imma_streamk_b4_s64_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ x_bias_ptr,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    const void* __restrict__ svh_ptr,
    void* __restrict__ y_out,
    float* __restrict__ streamk_accum,
    int32_t* __restrict__ streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES must be 1 or 2");

    constexpr int SUBSPACE_DIM = 64;
    constexpr int TILE_ROWS = 4;
    constexpr int U4_PER_TILE = 8;
    constexpr int M_CAP = N_TILES * IMMA_M8_TILE;

    __shared__ __align__(16) union {
        uint4 w[2][4][34];
        float red[4][M_CAP][17];
    } sh;
    __shared__ int sh_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t num_ctas = static_cast<int64_t>(gridDim.x);
    const int64_t cta_id = static_cast<int64_t>(blockIdx.x);
    const int64_t total_units =
        static_cast<int64_t>(total_quads) * static_cast<int64_t>(units_per_quad);
    const int u0 = static_cast<int>((total_units * cta_id) / num_ctas);
    const int u1 = static_cast<int>((total_units * (cta_id + 1)) / num_ctas);
    if (u0 >= u1) {
        mate_v3::v3_pdl_wait_dependents();
        mate_v3::v3_pdl_trigger_launch_completion();
        return;
    }

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int padded_in_u32 = padded_in >> 2;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const float w_scale_mul = 2.0f * mate_v3::v3_ldg_nc_f32(lut_f32);

    const uint32_t eff_depth =
        (L_DEPTH > 0) ? static_cast<uint32_t>(L_DEPTH)
                      : static_cast<uint32_t>(trellis_depth);
    const uint32_t m_bits = eff_depth - 4u;
    const uint32_t b_off_even = 32u - m_bits;
    const uint32_t shift_odd = 16u - m_bits;

    const int t_lo = group_id >> 2;
    const int t_hi = t_lo + 2;
    const int rr = group_id & 3;
    const int ld_t = lane >> 3;
    const int ld_u4 = lane & 7;

    const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_rot_i8);
    const int64_t out_stride_m = static_cast<int64_t>(out_features);

    int q_idx = u0 / units_per_quad;
    int quad_u0 = q_idx * units_per_quad;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int u = u0; u < u1; ) {
        const int quad_u1 = quad_u0 + units_per_quad;
        const int seg_u1 = (u1 < quad_u1) ? u1 : quad_u1;
        const int g_start = (u - quad_u0) * 4;
        int g_end = (seg_u1 - quad_u0) * 4;
        if (g_end > n_groups) {
            g_end = n_groups;
        }

        const int row_base = q_idx * 16;
        const int p_base = q_idx * 4;
        const int r_lo = row_base + group_id;
        const int r_hi = row_base + group_id + 8;
        const int p_lo =
            (p_base + t_lo < total_blocks) ? (p_base + t_lo) : (total_blocks - 1);
        const int p_hi =
            (p_base + t_hi < total_blocks) ? (p_base + t_hi) : (total_blocks - 1);
        const int p_w =
            (p_base + w < total_blocks) ? (p_base + w) : (total_blocks - 1);

        const uint4* ptr_w =
            packed_u4 + (static_cast<int64_t>(p_w) * n_groups + g_start) * U4_PER_TILE;

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        const int rem0 = g_end - g_start;
        const int lim0 = (rem0 >= 4) ? 32 : (rem0 * U4_PER_TILE);
        uint4 c_cur = (lane < lim0)
            ? mate_v3::v3_ldg_weight_na_u4(ptr_w + lane)
            : make_uint4(0u, 0u, 0u, 0u);

        if (!pdl_synced) {
            mate_v3::v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        int buf_idx = 0;
        #pragma unroll 1
        for (int g = g_start; g < g_end; g += 4) {
            sh.w[buf_idx][w][lane] = c_cur;
            uint4 c_next = make_uint4(0u, 0u, 0u, 0u);
            const int g_next = g + 4;
            if (g_next < g_end) {
                const int rem_next = g_end - g_next;
                const int lim_next = (rem_next >= 4) ? 32 : (rem_next * U4_PER_TILE);
                if (lane < lim_next) {
                    c_next = mate_v3::v3_ldg_weight_na_u4(ptr_w + 32 + lane);
                }
            }
            __syncthreads();

            const int g_w = g + w;
            if (g_w < g_end) {
                const uint4 grp_c = sh.w[buf_idx][ld_t][w * U4_PER_TILE + ld_u4];
                imma_compute_group_step<
                    64, 4, W_SCALES_FP16, L_DEPTH, N_TILES, HAS_X_BIAS>(
                    g_w,
                    grp_c,
                    grp_c,
                    x_u32,
                    x_scales,
                    x_bias_ptr,
                    tile_scales,
                    batch_m,
                    out_features,
                    padded_in_u32,
                    n_groups,
                    group_id,
                    tid_in_grp,
                    r_lo,
                    r_hi,
                    p_lo,
                    p_hi,
                    t_lo,
                    t_hi,
                    rr,
                    ih4_mult,
                    b_off_even,
                    shift_odd,
                    eff_depth,
                    w_scale_mul,
                    x_scales_dtype_code,
                    acc);
            }

            c_cur = c_next;
            ptr_w += 32;
            buf_idx ^= 1;
        }

        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
            sh.red[w][m0][group_id] = acc[nt][0];
            sh.red[w][m0 + 1][group_id] = acc[nt][1];
            sh.red[w][m0][group_id + 8] = acc[nt][2];
            sh.red[w][m0 + 1][group_id + 8] = acc[nt][3];
        }
        __syncthreads();

        const bool is_full_quad = (u == quad_u0) && (seg_u1 == quad_u1);
        if (is_full_quad) {
            #pragma unroll
            for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                const int r_loc = e & 15;
                const int m_loc = e >> 4;
                const int row = row_base + r_loc;
                if (row < out_features && m_loc < batch_m) {
                    float tot = sh.red[0][m_loc][r_loc] +
                                sh.red[1][m_loc][r_loc] +
                                sh.red[2][m_loc][r_loc] +
                                sh.red[3][m_loc][r_loc];
                    if (svh_ptr != nullptr) {
                        tot *= mate_v3::v3_to_f32_svh(svh_ptr, row, svh_dtype_code);
                    }
                    const int64_t out_idx =
                        static_cast<int64_t>(m_loc) * out_stride_m + row;
                    if (residual_ptr != nullptr) {
                        tot += mate_v3::v3_load_typed(
                            residual_ptr, out_idx, res_dtype_code);
                    }
                    mate_v3::v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                }
            }
        } else {
            const int64_t first_cta =
                (num_ctas * (static_cast<int64_t>(quad_u0) + 1) - 1) / total_units;
            const int64_t last_cta =
                (num_ctas * static_cast<int64_t>(quad_u1) - 1) / total_units;
            const int expected_parts = static_cast<int>(last_cta - first_cta + 1);
            float* quad_slot =
                streamk_accum + static_cast<int64_t>(q_idx) * (16 * M_CAP);

            #pragma unroll
            for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                const int r_loc = e & 15;
                const int m_loc = e >> 4;
                const int row = row_base + r_loc;
                if (row < out_features && m_loc < batch_m) {
                    const float tot = sh.red[0][m_loc][r_loc] +
                                      sh.red[1][m_loc][r_loc] +
                                      sh.red[2][m_loc][r_loc] +
                                      sh.red[3][m_loc][r_loc];
                    atomicAdd(quad_slot + e, tot);
                }
            }
            __threadfence();
            __syncthreads();

            if (tid == 0) {
                const int prev = atomicAdd(&streamk_count[q_idx], 1);
                const int last = (prev == expected_parts - 1) ? 1 : 0;
                if (last) {
                    atomicExch(&streamk_count[q_idx], 0);
                }
                sh_is_last = last;
            }
            __syncthreads();

            if (sh_is_last) {
                #pragma unroll
                for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                    const int r_loc = e & 15;
                    const int m_loc = e >> 4;
                    const int row = row_base + r_loc;
                    if (row < out_features && m_loc < batch_m) {
                        float tot = atomicExch(quad_slot + e, 0.0f);
                        if (svh_ptr != nullptr) {
                            tot *= mate_v3::v3_to_f32_svh(
                                svh_ptr, row, svh_dtype_code);
                        }
                        const int64_t out_idx =
                            static_cast<int64_t>(m_loc) * out_stride_m + row;
                        if (residual_ptr != nullptr) {
                            tot += mate_v3::v3_load_typed(
                                residual_ptr, out_idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(
                            y_out, out_idx, tot, out_dtype_code);
                    }
                }
            }
        }

        u = seg_u1;
        ++q_idx;
        quad_u0 = quad_u1;
        if (u < u1) {
            __syncthreads();
        }
    }

    if (!pdl_synced) {
        mate_v3::v3_pdl_wait_dependents();
    }
    mate_v3::v3_pdl_trigger_launch_completion();
}

template <bool W_SCALES_FP16, int L_DEPTH, int N_TILES, bool HAS_X_BIAS, int MIN_BLOCKS>
static inline void imma_streamk_b4_s64_prefer_l1_carveout_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_ih4_imma_streamk_b4_s64_kernel<
                    W_SCALES_FP16, L_DEPTH, N_TILES, HAS_X_BIAS, MIN_BLOCKS>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                25);
            cudaGetLastError();
            configured = true;
        }
    }
}

template <bool W_SCALES_FP16, int L_DEPTH, int N_TILES>
static inline void launch_imma_streamk_b4_s64_xbias(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* streamk_accum,
    int32_t* streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    constexpr int SK_MIN_BLOCKS = (N_TILES == 1) ? 6 : 4;
    const dim3 block(IMMA_M8_BLOCK_THREADS);
    if (x_bias_ptr != nullptr) {
        imma_streamk_b4_s64_prefer_l1_carveout_once<
            W_SCALES_FP16, L_DEPTH, N_TILES, true, SK_MIN_BLOCKS>(stream);
        mate_v3::v3_launch_pdl(
            trellis_ih4_imma_streamk_b4_s64_kernel<
                W_SCALES_FP16, L_DEPTH, N_TILES, true, SK_MIN_BLOCKS>,
            grid, block, 0, stream, use_pdl,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else {
        imma_streamk_b4_s64_prefer_l1_carveout_once<
            W_SCALES_FP16, L_DEPTH, N_TILES, false, SK_MIN_BLOCKS>(stream);
        mate_v3::v3_launch_pdl(
            trellis_ih4_imma_streamk_b4_s64_kernel<
                W_SCALES_FP16, L_DEPTH, N_TILES, false, SK_MIN_BLOCKS>,
            grid, block, 0, stream, use_pdl,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    }
}

template <bool W_SCALES_FP16, int N_TILES>
static inline void dispatch_imma_streamk_b4_s64_depth(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* streamk_accum,
    int32_t* streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    if (trellis_depth == 10) {
        launch_imma_streamk_b4_s64_xbias<W_SCALES_FP16, 10, N_TILES>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else if (trellis_depth == 12) {
        launch_imma_streamk_b4_s64_xbias<W_SCALES_FP16, 12, N_TILES>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else {
        launch_imma_streamk_b4_s64_xbias<W_SCALES_FP16, 0, N_TILES>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    }
}

template <bool W_SCALES_FP16>
static inline void dispatch_imma_streamk_b4_s64(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* streamk_accum,
    int32_t* streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    if (batch_m <= 8) {
        dispatch_imma_streamk_b4_s64_depth<W_SCALES_FP16, 1>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else {
        dispatch_imma_streamk_b4_s64_depth<W_SCALES_FP16, 2>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    }
}

// Kernel 1f: trellis_ih4_imma_streamk_s128_kernel
//   - Stream-K coalesced LDG.128 (384B/512B x 2 tiles per warp) + Swap-AB IMMA
//     for 3-bit L=10 and 4-bit L<=12 subspace_dim=128, M=2..16.
//   - 1 CTA (4 warps) cooperates on 16 output rows (8 tiles of 2 rows x 128 cols):
//       * Warp w loads 4 consecutive K-groups of tiles (p_base + w) and (p_base + 4 + w)
//         into ping-pong SMEM sh.w[buf][0..7][SMEM_STRIDE] (7,680 B for b3, 8,192 B for b4).
//       * After 1 __syncthreads() per 4 K-groups, warp w reads c_lo (tiles 0..3) and
//         c_hi (tiles 4..7) for group g+w and runs imma_compute_group_step<128, BITS, ...>.
template <
    int BITS,
    bool W_SCALES_FP16,
    int L_DEPTH,
    int N_TILES = 1,
    bool HAS_X_BIAS = false,
    int MIN_BLOCKS = (N_TILES == 1) ? 6 : 4>
__global__ void __launch_bounds__(IMMA_M8_BLOCK_THREADS, MIN_BLOCKS)
trellis_ih4_imma_streamk_s128_kernel(
    const int8_t* __restrict__ x_rot_i8,
    const void* __restrict__ x_scales,
    const int32_t* __restrict__ x_bias_ptr,
    const uint32_t* __restrict__ packed_u32,
    const void* __restrict__ tile_scales,
    const float* __restrict__ lut_f32,
    const void* __restrict__ residual_ptr,
    const void* __restrict__ svh_ptr,
    void* __restrict__ y_out,
    float* __restrict__ streamk_accum,
    int32_t* __restrict__ streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    static_assert(BITS == 3 || BITS == 4, "BITS must be 3 or 4");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES must be 1 or 2");

    constexpr int SUBSPACE_DIM = 128;
    constexpr int TILE_ROWS = 2;
    constexpr int U4_PER_TILE = 2 * BITS;
    constexpr int ACTIVE_W_LANES = 4 * U4_PER_TILE;
    // b3 needs stride 30 (6 mod 8) for conflict-free 6-u4 transpose; b4 has 8-u4 tiles
    // so every 8-lane quarter-warp hits all 32 banks cleanly even at stride 32 (8,192 B).
    constexpr int SMEM_STRIDE = (BITS == 3) ? 30 : 32;
    constexpr int M_CAP = N_TILES * IMMA_M8_TILE;

    __shared__ __align__(16) union {
        uint4 w[2][8][SMEM_STRIDE];
        float red[4][M_CAP][17];
    } sh;
    __shared__ int sh_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int64_t num_ctas = static_cast<int64_t>(gridDim.x);
    const int64_t cta_id = static_cast<int64_t>(blockIdx.x);
    const int64_t total_units =
        static_cast<int64_t>(total_quads) * static_cast<int64_t>(units_per_quad);
    const int u0 = static_cast<int>((total_units * cta_id) / num_ctas);
    const int u1 = static_cast<int>((total_units * (cta_id + 1)) / num_ctas);
    if (u0 >= u1) {
        mate_v3::v3_pdl_wait_dependents();
        mate_v3::v3_pdl_trigger_launch_completion();
        return;
    }

    const int n_groups = padded_in / SUBSPACE_DIM;
    const int padded_in_u32 = padded_in >> 2;
    const int total_blocks = (out_features + TILE_ROWS - 1) / TILE_ROWS;
    const float w_scale_mul = 2.0f * mate_v3::v3_ldg_nc_f32(lut_f32);

    const uint32_t eff_depth =
        (L_DEPTH > 0) ? static_cast<uint32_t>(L_DEPTH)
                      : static_cast<uint32_t>(trellis_depth);
    const uint32_t m_bits = eff_depth - static_cast<uint32_t>(BITS);
    const uint32_t b_off_even = 32u - m_bits;
    const uint32_t shift_odd = 16u - m_bits;

    const int t_lo = group_id >> 1;
    const int t_hi = t_lo + 4;
    const int rr = group_id & 1;
    const int ld_t = (lane < ACTIVE_W_LANES) ? (lane / U4_PER_TILE) : 0;
    const int ld_u4 = (lane < ACTIVE_W_LANES) ? (lane - ld_t * U4_PER_TILE) : 0;

    const uint4* packed_u4 = reinterpret_cast<const uint4*>(packed_u32);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_rot_i8);
    const int64_t out_stride_m = static_cast<int64_t>(out_features);

    int q_idx = u0 / units_per_quad;
    int quad_u0 = q_idx * units_per_quad;
    bool pdl_synced = false;

    #pragma unroll 1
    for (int u = u0; u < u1; ) {
        const int quad_u1 = quad_u0 + units_per_quad;
        const int seg_u1 = (u1 < quad_u1) ? u1 : quad_u1;
        const int g_start = (u - quad_u0) * 4;
        int g_end = (seg_u1 - quad_u0) * 4;
        if (g_end > n_groups) {
            g_end = n_groups;
        }

        const int row_base = q_idx * 16;
        const int p_base = q_idx * 8;
        const int r_lo = row_base + group_id;
        const int r_hi = row_base + group_id + 8;
        const int p_lo =
            (p_base + t_lo < total_blocks) ? (p_base + t_lo) : (total_blocks - 1);
        const int p_hi =
            (p_base + t_hi < total_blocks) ? (p_base + t_hi) : (total_blocks - 1);
        const int p_w_lo =
            (p_base + w < total_blocks) ? (p_base + w) : (total_blocks - 1);
        const int p_w_hi =
            (p_base + 4 + w < total_blocks) ? (p_base + 4 + w) : (total_blocks - 1);

        const uint4* ptr_w_lo =
            packed_u4 + (static_cast<int64_t>(p_w_lo) * n_groups + g_start) * U4_PER_TILE;
        const uint4* ptr_w_hi =
            packed_u4 + (static_cast<int64_t>(p_w_hi) * n_groups + g_start) * U4_PER_TILE;

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        const int rem0 = g_end - g_start;
        const int lim0 = (rem0 >= 4) ? ACTIVE_W_LANES : (rem0 * U4_PER_TILE);
        uint4 c_cur_lo = (lane < lim0)
            ? mate_v3::v3_ldg_weight_na_u4(ptr_w_lo + lane)
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 c_cur_hi = (lane < lim0)
            ? mate_v3::v3_ldg_weight_na_u4(ptr_w_hi + lane)
            : make_uint4(0u, 0u, 0u, 0u);

        if (!pdl_synced) {
            mate_v3::v3_pdl_wait_dependents();
            pdl_synced = true;
        }

        int buf_idx = 0;
        #pragma unroll 1
        for (int g = g_start; g < g_end; g += 4) {
            if (lane < ACTIVE_W_LANES) {
                sh.w[buf_idx][w][lane] = c_cur_lo;
                sh.w[buf_idx][w + 4][lane] = c_cur_hi;
            }
            uint4 c_next_lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 c_next_hi = make_uint4(0u, 0u, 0u, 0u);
            const int g_next = g + 4;
            if (g_next < g_end) {
                const int rem_next = g_end - g_next;
                const int lim_next =
                    (rem_next >= 4) ? ACTIVE_W_LANES : (rem_next * U4_PER_TILE);
                if (lane < lim_next) {
                    c_next_lo =
                        mate_v3::v3_ldg_weight_na_u4(ptr_w_lo + ACTIVE_W_LANES + lane);
                    c_next_hi =
                        mate_v3::v3_ldg_weight_na_u4(ptr_w_hi + ACTIVE_W_LANES + lane);
                }
            }
            __syncthreads();

            const int g_w = g + w;
            if (g_w < g_end) {
                const uint4 grp_c_lo = (lane < ACTIVE_W_LANES)
                    ? sh.w[buf_idx][ld_t][w * U4_PER_TILE + ld_u4]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint4 grp_c_hi = (lane < ACTIVE_W_LANES)
                    ? sh.w[buf_idx][ld_t + 4][w * U4_PER_TILE + ld_u4]
                    : make_uint4(0u, 0u, 0u, 0u);
                imma_compute_group_step<
                    128, BITS, W_SCALES_FP16, L_DEPTH, N_TILES, HAS_X_BIAS>(
                    g_w,
                    grp_c_lo,
                    grp_c_hi,
                    x_u32,
                    x_scales,
                    x_bias_ptr,
                    tile_scales,
                    batch_m,
                    out_features,
                    padded_in_u32,
                    n_groups,
                    group_id,
                    tid_in_grp,
                    r_lo,
                    r_hi,
                    p_lo,
                    p_hi,
                    t_lo,
                    t_lo,
                    rr,
                    ih4_mult,
                    b_off_even,
                    shift_odd,
                    eff_depth,
                    w_scale_mul,
                    x_scales_dtype_code,
                    acc);
            }

            c_cur_lo = c_next_lo;
            c_cur_hi = c_next_hi;
            ptr_w_lo += ACTIVE_W_LANES;
            ptr_w_hi += ACTIVE_W_LANES;
            buf_idx ^= 1;
        }

        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m0 = nt * IMMA_M8_TILE + 2 * tid_in_grp;
            sh.red[w][m0][group_id] = acc[nt][0];
            sh.red[w][m0 + 1][group_id] = acc[nt][1];
            sh.red[w][m0][group_id + 8] = acc[nt][2];
            sh.red[w][m0 + 1][group_id + 8] = acc[nt][3];
        }
        __syncthreads();

        const bool is_full_quad = (u == quad_u0) && (seg_u1 == quad_u1);
        if (is_full_quad) {
            #pragma unroll
            for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                const int r_loc = e & 15;
                const int m_loc = e >> 4;
                const int row = row_base + r_loc;
                if (row < out_features && m_loc < batch_m) {
                    float tot = sh.red[0][m_loc][r_loc] +
                                sh.red[1][m_loc][r_loc] +
                                sh.red[2][m_loc][r_loc] +
                                sh.red[3][m_loc][r_loc];
                    if (svh_ptr != nullptr) {
                        tot *= mate_v3::v3_to_f32_svh(svh_ptr, row, svh_dtype_code);
                    }
                    const int64_t out_idx =
                        static_cast<int64_t>(m_loc) * out_stride_m + row;
                    if (residual_ptr != nullptr) {
                        tot += mate_v3::v3_load_typed(
                            residual_ptr, out_idx, res_dtype_code);
                    }
                    mate_v3::v3_store_typed(y_out, out_idx, tot, out_dtype_code);
                }
            }
        } else {
            const int64_t first_cta =
                (num_ctas * (static_cast<int64_t>(quad_u0) + 1) - 1) / total_units;
            const int64_t last_cta =
                (num_ctas * static_cast<int64_t>(quad_u1) - 1) / total_units;
            const int expected_parts = static_cast<int>(last_cta - first_cta + 1);
            float* quad_slot =
                streamk_accum + static_cast<int64_t>(q_idx) * (16 * M_CAP);

            #pragma unroll
            for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                const int r_loc = e & 15;
                const int m_loc = e >> 4;
                const int row = row_base + r_loc;
                if (row < out_features && m_loc < batch_m) {
                    const float tot = sh.red[0][m_loc][r_loc] +
                                      sh.red[1][m_loc][r_loc] +
                                      sh.red[2][m_loc][r_loc] +
                                      sh.red[3][m_loc][r_loc];
                    atomicAdd(quad_slot + e, tot);
                }
            }
            __threadfence();
            __syncthreads();

            if (tid == 0) {
                const int prev = atomicAdd(&streamk_count[q_idx], 1);
                const int last = (prev == expected_parts - 1) ? 1 : 0;
                if (last) {
                    atomicExch(&streamk_count[q_idx], 0);
                }
                sh_is_last = last;
            }
            __syncthreads();

            if (sh_is_last) {
                #pragma unroll
                for (int e = tid; e < 16 * M_CAP; e += IMMA_M8_BLOCK_THREADS) {
                    const int r_loc = e & 15;
                    const int m_loc = e >> 4;
                    const int row = row_base + r_loc;
                    if (row < out_features && m_loc < batch_m) {
                        float tot = atomicExch(quad_slot + e, 0.0f);
                        if (svh_ptr != nullptr) {
                            tot *= mate_v3::v3_to_f32_svh(
                                svh_ptr, row, svh_dtype_code);
                        }
                        const int64_t out_idx =
                            static_cast<int64_t>(m_loc) * out_stride_m + row;
                        if (residual_ptr != nullptr) {
                            tot += mate_v3::v3_load_typed(
                                residual_ptr, out_idx, res_dtype_code);
                        }
                        mate_v3::v3_store_typed(
                            y_out, out_idx, tot, out_dtype_code);
                    }
                }
            }
        }

        u = seg_u1;
        ++q_idx;
        quad_u0 = quad_u1;
        if (u < u1) {
            __syncthreads();
        }
    }

    if (!pdl_synced) {
        mate_v3::v3_pdl_wait_dependents();
    }
    mate_v3::v3_pdl_trigger_launch_completion();
}

template <int BITS, bool W_SCALES_FP16, int L_DEPTH, int N_TILES, bool HAS_X_BIAS, int MIN_BLOCKS>
static inline void imma_streamk_s128_prefer_smem_once(cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(
                trellis_ih4_imma_streamk_s128_kernel<
                    BITS, W_SCALES_FP16, L_DEPTH, N_TILES, HAS_X_BIAS, MIN_BLOCKS>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                50);
            cudaGetLastError();
            configured = true;
        }
    }
}

template <int BITS, bool W_SCALES_FP16, int L_DEPTH, int N_TILES>
static inline void launch_imma_streamk_s128_xbias(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* streamk_accum,
    int32_t* streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    constexpr int SK_MIN_BLOCKS = 4;
    const dim3 block(IMMA_M8_BLOCK_THREADS);
    if (x_bias_ptr != nullptr) {
        imma_streamk_s128_prefer_smem_once<
            BITS, W_SCALES_FP16, L_DEPTH, N_TILES, true, SK_MIN_BLOCKS>(stream);
        mate_v3::v3_launch_pdl(
            trellis_ih4_imma_streamk_s128_kernel<
                BITS, W_SCALES_FP16, L_DEPTH, N_TILES, true, SK_MIN_BLOCKS>,
            grid, block, 0, stream, use_pdl,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else {
        imma_streamk_s128_prefer_smem_once<
            BITS, W_SCALES_FP16, L_DEPTH, N_TILES, false, SK_MIN_BLOCKS>(stream);
        mate_v3::v3_launch_pdl(
            trellis_ih4_imma_streamk_s128_kernel<
                BITS, W_SCALES_FP16, L_DEPTH, N_TILES, false, SK_MIN_BLOCKS>,
            grid, block, 0, stream, use_pdl,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    }
}

template <int BITS, bool W_SCALES_FP16, int N_TILES>
static inline void dispatch_imma_streamk_s128_depth(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* streamk_accum,
    int32_t* streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    if constexpr (BITS == 3) {
        launch_imma_streamk_s128_xbias<3, W_SCALES_FP16, 10, N_TILES>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else {
        if (trellis_depth == 10) {
            launch_imma_streamk_s128_xbias<4, W_SCALES_FP16, 10, N_TILES>(
                grid, use_pdl, stream,
                x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
                batch_m, out_features, padded_in, trellis_depth, ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
                total_quads, units_per_quad);
        } else if (trellis_depth == 12) {
            launch_imma_streamk_s128_xbias<4, W_SCALES_FP16, 12, N_TILES>(
                grid, use_pdl, stream,
                x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
                batch_m, out_features, padded_in, trellis_depth, ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
                total_quads, units_per_quad);
        } else {
            launch_imma_streamk_s128_xbias<4, W_SCALES_FP16, 0, N_TILES>(
                grid, use_pdl, stream,
                x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
                batch_m, out_features, padded_in, trellis_depth, ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
                total_quads, units_per_quad);
        }
    }
}

template <int BITS, bool W_SCALES_FP16>
static inline void dispatch_imma_streamk_s128(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* streamk_accum,
    int32_t* streamk_count,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int total_quads,
    int units_per_quad) {
    if (batch_m <= 8) {
        dispatch_imma_streamk_s128_depth<BITS, W_SCALES_FP16, 1>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    } else {
        dispatch_imma_streamk_s128_depth<BITS, W_SCALES_FP16, 2>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, streamk_accum, streamk_count,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code,
            total_quads, units_per_quad);
    }
}

template <int SUBSPACE_DIM, int BITS, bool W_SCALES_FP16, int L_DEPTH, int N_TILES>
static inline void launch_imma_m8_kernel_xbias(
    dim3 grid,
    dim3 block,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int split_k) {
    if (x_bias_ptr != nullptr) {
        imma_prefer_l1_carveout_once<
            SUBSPACE_DIM, BITS, W_SCALES_FP16, L_DEPTH, N_TILES, true>(stream);
        mate_v3::v3_launch_pdl(
            trellis_ih4_imma_m8_kernel<
                SUBSPACE_DIM, BITS, W_SCALES_FP16, L_DEPTH, N_TILES, true>,
            grid, block, 0, stream, use_pdl,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, partials,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k);
    } else {
        imma_prefer_l1_carveout_once<
            SUBSPACE_DIM, BITS, W_SCALES_FP16, L_DEPTH, N_TILES, false>(stream);
        mate_v3::v3_launch_pdl(
            trellis_ih4_imma_m8_kernel<
                SUBSPACE_DIM, BITS, W_SCALES_FP16, L_DEPTH, N_TILES, false>,
            grid, block, 0, stream, use_pdl,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, partials,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k);
    }
}

template <int SUBSPACE_DIM, bool W_SCALES_FP16, int N_TILES>
static inline void dispatch_imma_m8_bits_depth(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int split_k,
    bool use_pairlut,
    bool use_coal) {
    const dim3 block(IMMA_M8_BLOCK_THREADS);
    if (bits == 3) {
        if constexpr (SUBSPACE_DIM == 64) {
            if (use_pairlut) {
                imma_pairlut_prefer_smem_once<W_SCALES_FP16, N_TILES>(stream);
                mate_v3::v3_launch_pdl(
                    trellis_ih4_imma_b3_s64_pairlut_kernel<W_SCALES_FP16, N_TILES>,
                    grid, block, 0, stream, use_pdl,
                    x_rot_i8, x_scales, packed_u32, tile_scales, lut_f32,
                    res_ptr, svh_ptr, y_out, partials,
                    batch_m, out_features, padded_in, ih4_mult,
                    x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                    out_dtype_code, split_k);
                return;
            }
            if (use_coal) {
                constexpr int COAL_MIN_BLOCKS = (N_TILES == 1) ? 6 : 4;
                if (x_bias_ptr != nullptr) {
                    imma_coal_prefer_smem_once<
                        W_SCALES_FP16, N_TILES, true, COAL_MIN_BLOCKS>(stream);
                    mate_v3::v3_launch_pdl(
                        trellis_ih4_imma_b3_s64_coal_kernel<
                            W_SCALES_FP16, N_TILES, true, COAL_MIN_BLOCKS>,
                        grid, block, 0, stream, use_pdl,
                        x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                        res_ptr, svh_ptr, y_out, partials,
                        batch_m, out_features, padded_in, ih4_mult,
                        x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                        out_dtype_code, split_k);
                } else {
                    imma_coal_prefer_smem_once<
                        W_SCALES_FP16, N_TILES, false, COAL_MIN_BLOCKS>(stream);
                    mate_v3::v3_launch_pdl(
                        trellis_ih4_imma_b3_s64_coal_kernel<
                            W_SCALES_FP16, N_TILES, false, COAL_MIN_BLOCKS>,
                        grid, block, 0, stream, use_pdl,
                        x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                        res_ptr, svh_ptr, y_out, partials,
                        batch_m, out_features, padded_in, ih4_mult,
                        x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                        out_dtype_code, split_k);
                }
                return;
            }
        }
        launch_imma_m8_kernel_xbias<SUBSPACE_DIM, 3, W_SCALES_FP16, 10, N_TILES>(
            grid, block, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, partials,
            batch_m, out_features, padded_in, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k);
    } else {
        if (trellis_depth == 10) {
            launch_imma_m8_kernel_xbias<SUBSPACE_DIM, 4, W_SCALES_FP16, 10, N_TILES>(
                grid, block, use_pdl, stream,
                x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                res_ptr, svh_ptr, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth, ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k);
        } else if (trellis_depth == 9) {
            launch_imma_m8_kernel_xbias<SUBSPACE_DIM, 4, W_SCALES_FP16, 9, N_TILES>(
                grid, block, use_pdl, stream,
                x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                res_ptr, svh_ptr, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth, ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k);
        } else if (trellis_depth == 8) {
            launch_imma_m8_kernel_xbias<SUBSPACE_DIM, 4, W_SCALES_FP16, 8, N_TILES>(
                grid, block, use_pdl, stream,
                x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                res_ptr, svh_ptr, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth, ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k);
        } else {
            launch_imma_m8_kernel_xbias<SUBSPACE_DIM, 4, W_SCALES_FP16, 0, N_TILES>(
                grid, block, use_pdl, stream,
                x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
                res_ptr, svh_ptr, y_out, partials,
                batch_m, out_features, padded_in, trellis_depth, ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k);
        }
    }
}

template <int SUBSPACE_DIM, bool W_SCALES_FP16>
static inline void dispatch_imma_m8_ntiles(
    dim3 grid,
    bool use_pdl,
    cudaStream_t stream,
    const int8_t* x_rot_i8,
    const void* x_scales,
    const int32_t* x_bias_ptr,
    const uint32_t* packed_u32,
    const void* tile_scales,
    const float* lut_f32,
    const void* res_ptr,
    const void* svh_ptr,
    void* y_out,
    float* partials,
    int batch_m,
    int out_features,
    int padded_in,
    int bits,
    int trellis_depth,
    uint32_t ih4_mult,
    int x_scales_dtype_code,
    int res_dtype_code,
    int svh_dtype_code,
    int out_dtype_code,
    int split_k,
    bool use_pairlut,
    bool use_coal) {
    if (batch_m <= 8) {
        dispatch_imma_m8_bits_depth<SUBSPACE_DIM, W_SCALES_FP16, 1>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, partials,
            batch_m, out_features, padded_in, bits, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k,
            use_pairlut, use_coal);
    } else {
        dispatch_imma_m8_bits_depth<SUBSPACE_DIM, W_SCALES_FP16, 2>(
            grid, use_pdl, stream,
            x_rot_i8, x_scales, x_bias_ptr, packed_u32, tile_scales, lut_f32,
            res_ptr, svh_ptr, y_out, partials,
            batch_m, out_features, padded_in, bits, trellis_depth, ih4_mult,
            x_scales_dtype_code, res_dtype_code, svh_dtype_code, out_dtype_code, split_k,
            use_pairlut, use_coal);
    }
}

inline torch::Tensor mate_cuda_trellis_ih4_imma_m8(
    torch::Tensor x_rot_i8,
    torch::Tensor x_scales,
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
    c10::optional<torch::Tensor> residual = c10::nullopt,
    int64_t out_dtype_code = 0,
    c10::optional<torch::Tensor> svh = c10::nullopt,
    c10::optional<torch::Tensor> x_bias = c10::nullopt,
    int64_t kernel_mode = 0) {
    TORCH_CHECK(x_rot_i8.is_cuda(), "x_rot_i8 must be a CUDA tensor");
    TORCH_CHECK(x_scales.is_cuda(), "x_scales must be a CUDA tensor");
    TORCH_CHECK(packed.is_cuda(), "packed must be a CUDA tensor");
    TORCH_CHECK(tile_scales.is_cuda(), "tile_scales must be a CUDA tensor");
    TORCH_CHECK(lut_f32.is_cuda(), "lut_f32 must be a CUDA tensor");
    TORCH_CHECK(x_rot_i8.scalar_type() == torch::kChar,
                "x_rot_i8 must have int8 dtype");
    TORCH_CHECK(lut_f32.scalar_type() == torch::kFloat32 && lut_f32.numel() >= 1,
                "lut_f32 must be non-empty float32");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    TORCH_CHECK(padded_in > 0 && (padded_in % subspace_dim) == 0,
                "padded_in must be positive and divisible by subspace_dim");
    TORCH_CHECK(out_features >= 0, "out_features must be non-negative");
    TORCH_CHECK((bits == 3 && trellis_depth == 10) ||
                (bits == 4 && trellis_depth >= 6 && trellis_depth <= 12),
                "mate_cuda_trellis_ih4_imma_m8 requires (bits==3, L==10) or (bits==4, L<=12)");

    c10::cuda::CUDAGuard device_guard(x_rot_i8.device());
    auto xi_c = x_rot_i8.contiguous();
    if ((reinterpret_cast<uintptr_t>(xi_c.data_ptr()) & 15u) != 0u) {
        xi_c = xi_c.clone();
    }
    auto xs_c = x_scales.contiguous();
    auto pk_c = packed.contiguous();
    if ((reinterpret_cast<uintptr_t>(pk_c.data_ptr()) & 15u) != 0u) {
        pk_c = pk_c.clone();
    }
    auto ts_c = tile_scales.contiguous();
    auto lut_c = lut_f32.contiguous();

    TORCH_CHECK(xi_c.numel() % padded_in == 0,
                "x_rot_i8 numel must be divisible by padded_in");
    const int64_t batch_m = xi_c.numel() / padded_in;
    TORCH_CHECK(batch_m >= 1 && batch_m <= 16,
                "mate_cuda_trellis_ih4_imma_m8 requires 1 <= M <= 16");

    std::vector<int64_t> out_sizes;
    if (xi_c.dim() >= 2 && xi_c.size(-1) == padded_in) {
        out_sizes.assign(xi_c.sizes().begin(), xi_c.sizes().end());
        out_sizes.back() = out_features;
    } else {
        out_sizes = {batch_m, out_features};
    }
    const c10::ScalarType out_st = mate_v3::v3_code_to_scalar_type(out_dtype_code);
    auto y_out = torch::empty(out_sizes, xi_c.options().dtype(out_st));
    if (out_features == 0) {
        return y_out;
    }

    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t tile_rows = 256 / subspace_dim;
    const int64_t total_blocks = (out_features + tile_rows - 1) / tile_rows;
    const int64_t expected_bytes = total_blocks * n_groups * ((256 * bits) / 8);
    TORCH_CHECK(static_cast<int64_t>(pk_c.nbytes()) >= expected_bytes,
                "packed buffer too small for matrix dimensions");
    TORCH_CHECK(xs_c.numel() >= batch_m * n_groups,
                "x_scales buffer too small");
    TORCH_CHECK(ts_c.numel() >= total_blocks * n_groups,
                "tile_scales buffer too small");
    TORCH_CHECK(ts_c.scalar_type() == torch::kFloat16 ||
                ts_c.scalar_type() == torch::kFloat32,
                "tile_scales must be float16 or float32");

    const int x_scales_dtype_code =
        mate_v3::v3_scalar_type_to_code(xs_c.scalar_type());
    const bool w_scales_fp16 = (ts_c.scalar_type() == torch::kFloat16);

    torch::Tensor res_c;
    const void* res_ptr = nullptr;
    int res_dtype_code = 0;
    if (residual.has_value() && residual.value().defined() &&
        residual.value().numel() > 0) {
        res_c = residual.value().contiguous();
        TORCH_CHECK(res_c.is_cuda(), "residual must be a CUDA tensor");
        TORCH_CHECK(res_c.numel() == batch_m * out_features,
                    "residual numel must equal batch_m * out_features");
        res_ptr = res_c.data_ptr();
        res_dtype_code = mate_v3::v3_scalar_type_to_code(res_c.scalar_type());
    }

    torch::Tensor svh_c;
    const void* svh_ptr = nullptr;
    int svh_dtype_code = 0;
    if (svh.has_value() && svh.value().defined() && svh.value().numel() > 0) {
        svh_c = svh.value().contiguous();
        TORCH_CHECK(svh_c.is_cuda(), "svh must be a CUDA tensor");
        TORCH_CHECK(svh_c.numel() == out_features,
                    "svh numel must equal out_features");
        svh_ptr = svh_c.data_ptr();
        svh_dtype_code = mate_v3::v3_scalar_type_to_code(svh_c.scalar_type());
    }

    torch::Tensor xb_c;
    const int32_t* x_bias_ptr = nullptr;
    if (x_bias.has_value() && x_bias.value().defined() &&
        x_bias.value().numel() > 0) {
        const auto& xb_in = x_bias.value();
        const int64_t n_blocks_64 = padded_in / 64;
        TORCH_CHECK(xb_in.is_cuda(), "x_bias must be a CUDA tensor");
        TORCH_CHECK(xb_in.scalar_type() == torch::kInt32,
                    "x_bias must have int32 dtype");
        TORCH_CHECK(xb_in.numel() >= batch_m * n_blocks_64,
                    "x_bias buffer too small");
        xb_c = xb_in.contiguous();
        x_bias_ptr = xb_c.data_ptr<int32_t>();
    }

    const cudaDeviceProp* dev_prop = at::cuda::getCurrentDeviceProperties();
    const int sm_count =
        (dev_prop->multiProcessorCount > 0) ? dev_prop->multiProcessorCount : 58;
    const bool use_pdl = mate_v3::v3_device_supports_pdl(dev_prop->major);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const uint32_t ih4_mult =
        (static_cast<uint32_t>(a1 & 0xFFFF) << 16) |
        static_cast<uint32_t>(a0 & 0xFFFF);
    const uint32_t* pk_ptr = reinterpret_cast<const uint32_t*>(pk_c.data_ptr());

    const bool mode_streamk =
        (kernel_mode == 1) || (kernel_mode == 0 && imma_streamk_enabled());
    const bool mode_coal =
        (kernel_mode == 3) || (kernel_mode == 0 && imma_coal_enabled());
    const bool mode_pairlut =
        (kernel_mode == 0 && imma_pairlut_enabled());

    const bool allow_streamk_b3_s64 =
        (bits == 3 && subspace_dim == 64 && trellis_depth == 10 &&
         !mode_pairlut && !mode_coal);
    const bool allow_streamk_b4_s64 =
        (bits == 4 && subspace_dim == 64 &&
         trellis_depth >= 6 && trellis_depth <= 12);
    const bool allow_streamk_s128 =
        (subspace_dim == 128 &&
         ((bits == 3 && trellis_depth == 10) ||
          (bits == 4 && trellis_depth >= 6 && trellis_depth <= 12)));

    if ((allow_streamk_b3_s64 || allow_streamk_b4_s64 || allow_streamk_s128) &&
        batch_m >= 2 && batch_m <= 16 &&
        mode_streamk) {
        const int64_t total_quads = (out_features + 15) / 16;
        const int64_t units_per_quad = (n_groups + 3) >> 2;
        const int64_t total_units = total_quads * units_per_quad;
        if (total_quads > 0 && units_per_quad > 0 &&
            total_units <= 0x7FFFFFFFLL) {
            const int dev_idx = static_cast<int>(xi_c.device().index());
            const ImmaStreamKWorkspacePtrs ws =
                imma_get_streamk_workspace(dev_idx, total_quads, stream);
            if (ws.accum != nullptr && ws.count != nullptr) {
                const int occ_ctas =
                    (subspace_dim == 128) ? 4 : ((batch_m <= 8) ? 6 : 4);
                int num_ctas = sm_count * occ_ctas;
                if (static_cast<int64_t>(num_ctas) > total_units) {
                    const int max_ctas = static_cast<int>(total_units);
                    num_ctas = (max_ctas >= sm_count)
                        ? ((max_ctas / sm_count) * sm_count)
                        : max_ctas;
                }
                if (num_ctas < 1) {
                    num_ctas = 1;
                }
                const int slot = imma_next_streamk_slot();
                float* accum_slot =
                    ws.accum + static_cast<int64_t>(slot) * ws.accum_slot_stride;
                int32_t* count_slot =
                    ws.count + static_cast<int64_t>(slot) * ws.count_slot_stride;
                const dim3 sk_grid(static_cast<unsigned int>(num_ctas), 1u, 1u);
                if (subspace_dim == 64 && bits == 3) {
                    if (w_scales_fp16) {
                        dispatch_imma_streamk_b3_s64<true>(
                            sk_grid, use_pdl, stream,
                            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                            pk_ptr, ts_c.data_ptr(),
                            lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                            y_out.data_ptr(),
                            accum_slot, count_slot,
                            static_cast<int>(batch_m), static_cast<int>(out_features),
                            static_cast<int>(padded_in), ih4_mult,
                            x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                            static_cast<int>(out_dtype_code),
                            static_cast<int>(total_quads),
                            static_cast<int>(units_per_quad));
                    } else {
                        dispatch_imma_streamk_b3_s64<false>(
                            sk_grid, use_pdl, stream,
                            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                            pk_ptr, ts_c.data_ptr(),
                            lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                            y_out.data_ptr(),
                            accum_slot, count_slot,
                            static_cast<int>(batch_m), static_cast<int>(out_features),
                            static_cast<int>(padded_in), ih4_mult,
                            x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                            static_cast<int>(out_dtype_code),
                            static_cast<int>(total_quads),
                            static_cast<int>(units_per_quad));
                    }
                } else if (subspace_dim == 64 && bits == 4) {
                    if (w_scales_fp16) {
                        dispatch_imma_streamk_b4_s64<true>(
                            sk_grid, use_pdl, stream,
                            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                            pk_ptr, ts_c.data_ptr(),
                            lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                            y_out.data_ptr(),
                            accum_slot, count_slot,
                            static_cast<int>(batch_m), static_cast<int>(out_features),
                            static_cast<int>(padded_in), static_cast<int>(trellis_depth),
                            ih4_mult,
                            x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                            static_cast<int>(out_dtype_code),
                            static_cast<int>(total_quads),
                            static_cast<int>(units_per_quad));
                    } else {
                        dispatch_imma_streamk_b4_s64<false>(
                            sk_grid, use_pdl, stream,
                            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                            pk_ptr, ts_c.data_ptr(),
                            lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                            y_out.data_ptr(),
                            accum_slot, count_slot,
                            static_cast<int>(batch_m), static_cast<int>(out_features),
                            static_cast<int>(padded_in), static_cast<int>(trellis_depth),
                            ih4_mult,
                            x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                            static_cast<int>(out_dtype_code),
                            static_cast<int>(total_quads),
                            static_cast<int>(units_per_quad));
                    }
                } else if (bits == 3) {
                    if (w_scales_fp16) {
                        dispatch_imma_streamk_s128<3, true>(
                            sk_grid, use_pdl, stream,
                            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                            pk_ptr, ts_c.data_ptr(),
                            lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                            y_out.data_ptr(),
                            accum_slot, count_slot,
                            static_cast<int>(batch_m), static_cast<int>(out_features),
                            static_cast<int>(padded_in), static_cast<int>(trellis_depth),
                            ih4_mult,
                            x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                            static_cast<int>(out_dtype_code),
                            static_cast<int>(total_quads),
                            static_cast<int>(units_per_quad));
                    } else {
                        dispatch_imma_streamk_s128<3, false>(
                            sk_grid, use_pdl, stream,
                            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                            pk_ptr, ts_c.data_ptr(),
                            lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                            y_out.data_ptr(),
                            accum_slot, count_slot,
                            static_cast<int>(batch_m), static_cast<int>(out_features),
                            static_cast<int>(padded_in), static_cast<int>(trellis_depth),
                            ih4_mult,
                            x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                            static_cast<int>(out_dtype_code),
                            static_cast<int>(total_quads),
                            static_cast<int>(units_per_quad));
                    }
                } else {
                    if (w_scales_fp16) {
                        dispatch_imma_streamk_s128<4, true>(
                            sk_grid, use_pdl, stream,
                            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                            pk_ptr, ts_c.data_ptr(),
                            lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                            y_out.data_ptr(),
                            accum_slot, count_slot,
                            static_cast<int>(batch_m), static_cast<int>(out_features),
                            static_cast<int>(padded_in), static_cast<int>(trellis_depth),
                            ih4_mult,
                            x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                            static_cast<int>(out_dtype_code),
                            static_cast<int>(total_quads),
                            static_cast<int>(units_per_quad));
                    } else {
                        dispatch_imma_streamk_s128<4, false>(
                            sk_grid, use_pdl, stream,
                            xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                            pk_ptr, ts_c.data_ptr(),
                            lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                            y_out.data_ptr(),
                            accum_slot, count_slot,
                            static_cast<int>(batch_m), static_cast<int>(out_features),
                            static_cast<int>(padded_in), static_cast<int>(trellis_depth),
                            ih4_mult,
                            x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                            static_cast<int>(out_dtype_code),
                            static_cast<int>(total_quads),
                            static_cast<int>(units_per_quad));
                    }
                }
                return y_out;
            }
        }
    }

    const int64_t grid_n = (out_features + 63) / 64;
    int split_k = 1;
    if (grid_n < static_cast<int64_t>(sm_count) * 3 && n_groups >= 16) {
        const int64_t target_ctas = static_cast<int64_t>(sm_count) * 5;
        int64_t cand = (target_ctas + grid_n - 1) / grid_n;
        cand = std::min<int64_t>(8, std::min<int64_t>(n_groups / 8, cand));
        if (cand > 1) {
            const int64_t g_per = (n_groups + cand - 1) / cand;
            const int64_t eff_sk = (n_groups + g_per - 1) / g_per;
            if (eff_sk > 1) {
                split_k = static_cast<int>(eff_sk);
            }
        }
    }

    torch::Tensor partials_buf;
    float* partials_ptr = nullptr;
    if (split_k > 1) {
        partials_buf = torch::empty(
            {split_k, batch_m, out_features},
            xi_c.options().dtype(torch::kFloat32));
        partials_ptr = partials_buf.data_ptr<float>();
    }

    const dim3 grid(
        static_cast<unsigned int>(grid_n),
        1u,
        static_cast<unsigned int>(split_k));

    if (subspace_dim == 128) {
        if (w_scales_fp16) {
            dispatch_imma_m8_ntiles<128, true>(
                grid, use_pdl, stream,
                xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                pk_ptr, ts_c.data_ptr(),
                lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                y_out.data_ptr(), partials_ptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                static_cast<int>(out_dtype_code), split_k,
                mode_pairlut, mode_coal);
        } else {
            dispatch_imma_m8_ntiles<128, false>(
                grid, use_pdl, stream,
                xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                pk_ptr, ts_c.data_ptr(),
                lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                y_out.data_ptr(), partials_ptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                static_cast<int>(out_dtype_code), split_k,
                mode_pairlut, mode_coal);
        }
    } else {
        if (w_scales_fp16) {
            dispatch_imma_m8_ntiles<64, true>(
                grid, use_pdl, stream,
                xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                pk_ptr, ts_c.data_ptr(),
                lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                y_out.data_ptr(), partials_ptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                static_cast<int>(out_dtype_code), split_k,
                mode_pairlut, mode_coal);
        } else {
            dispatch_imma_m8_ntiles<64, false>(
                grid, use_pdl, stream,
                xi_c.data_ptr<int8_t>(), xs_c.data_ptr(), x_bias_ptr,
                pk_ptr, ts_c.data_ptr(),
                lut_c.data_ptr<float>(), res_ptr, svh_ptr,
                y_out.data_ptr(), partials_ptr,
                static_cast<int>(batch_m), static_cast<int>(out_features),
                static_cast<int>(padded_in), static_cast<int>(bits),
                static_cast<int>(trellis_depth), ih4_mult,
                x_scales_dtype_code, res_dtype_code, svh_dtype_code,
                static_cast<int>(out_dtype_code), split_k,
                mode_pairlut, mode_coal);
        }
    }

    if (split_k > 1) {
        const int64_t total_elems = batch_m * out_features;
        const int red_threads = 256;
        const int red_blocks =
            static_cast<int>((total_elems + red_threads - 1) / red_threads);
        mate_v3::v3_splitk_reduce_cast_kernel<<<red_blocks, red_threads, 0, stream>>>(
            partials_ptr,
            res_ptr,
            y_out.data_ptr(),
            split_k,
            total_elems,
            res_dtype_code,
            static_cast<int>(out_dtype_code),
            svh_ptr,
            svh_dtype_code,
            out_features);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return y_out;
}

// Kernel 2: mate_cuda_quantize_rotated_i8
//   - Single-launch 1-warp-per-group symmetric INT8 quantizer (0 SMEM).
//   - Matches quantize_rotated_group_i8: sc = (amax > 1e-8) ? amax / 127 : 1.0,
//     q = clamp(rintf(x * inv_sc), -127, 127).

__device__ __forceinline__ int8_t imma_quant_elem_i8(float v, float inv_scale) {
    int q = static_cast<int>(rintf(v * inv_scale));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

template <typename InT, int SUBSPACE_DIM>
__global__ void quantize_rotated_i8_kernel(
    const InT* __restrict__ x_rot,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scales,
    int64_t total_groups) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_blk = tid >> 5;
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t grp =
        static_cast<int64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    if (grp >= total_groups) {
        return;
    }

    const int64_t base = grp * SUBSPACE_DIM;
    if constexpr (SUBSPACE_DIM == 64) {
        const int64_t idx = base + lane * 2;
        const float v0 = mate_v3::v3_to_f32(x_rot[idx + 0]);
        const float v1 = mate_v3::v3_to_f32(x_rot[idx + 1]);
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
        }
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        const char2 packed_q = make_char2(
            imma_quant_elem_i8(v0, inv),
            imma_quant_elem_i8(v1, inv));
        reinterpret_cast<char2*>(x_i8 + base)[lane] = packed_q;
        if (lane == 0) {
            x_scales[grp] = sc;
        }
    } else {
        const int64_t idx = base + lane * 4;
        const float v0 = mate_v3::v3_to_f32(x_rot[idx + 0]);
        const float v1 = mate_v3::v3_to_f32(x_rot[idx + 1]);
        const float v2 = mate_v3::v3_to_f32(x_rot[idx + 2]);
        const float v3 = mate_v3::v3_to_f32(x_rot[idx + 3]);
        float amax = fmaxf(
            fmaxf(fabsf(v0), fabsf(v1)),
            fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
        }
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        const char4 packed_q = make_char4(
            imma_quant_elem_i8(v0, inv),
            imma_quant_elem_i8(v1, inv),
            imma_quant_elem_i8(v2, inv),
            imma_quant_elem_i8(v3, inv));
        reinterpret_cast<char4*>(x_i8 + base)[lane] = packed_q;
        if (lane == 0) {
            x_scales[grp] = sc;
        }
    }
}

template <typename InT>
static inline void launch_quantize_rotated_i8_typed(
    const InT* x_ptr,
    int8_t* i8_ptr,
    float* sc_ptr,
    int64_t total_groups,
    int64_t subspace_dim,
    cudaStream_t stream) {
    const int threads = (total_groups <= 256) ? 64 : 128;
    const int warps_per_blk = threads >> 5;
    const int grid =
        static_cast<int>((total_groups + warps_per_blk - 1) / warps_per_blk);
    if (subspace_dim == 128) {
        quantize_rotated_i8_kernel<InT, 128><<<grid, threads, 0, stream>>>(
            x_ptr, i8_ptr, sc_ptr, total_groups);
    } else {
        quantize_rotated_i8_kernel<InT, 64><<<grid, threads, 0, stream>>>(
            x_ptr, i8_ptr, sc_ptr, total_groups);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<torch::Tensor, torch::Tensor> mate_cuda_quantize_rotated_i8(
    torch::Tensor x_rot,
    int64_t subspace_dim) {
    TORCH_CHECK(x_rot.is_cuda(), "x_rot must be a CUDA tensor");
    TORCH_CHECK(x_rot.dim() >= 2, "x_rot must be at least 2D");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    const int64_t padded_in = x_rot.size(-1);
    TORCH_CHECK(padded_in > 0 && (padded_in % subspace_dim) == 0,
                "x_rot last dim must be positive and divisible by subspace_dim");

    c10::cuda::CUDAGuard device_guard(x_rot.device());
    auto x_c = x_rot.contiguous();
    const int64_t batch_m = x_c.numel() / padded_in;
    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t total_groups = batch_m * n_groups;

    std::vector<int64_t> i8_sizes(x_c.sizes().begin(), x_c.sizes().end());
    std::vector<int64_t> sc_sizes(x_c.sizes().begin(), x_c.sizes().end());
    sc_sizes.back() = n_groups;

    auto x_i8 = torch::empty(i8_sizes, x_c.options().dtype(torch::kChar));
    auto x_scales = torch::empty(sc_sizes, x_c.options().dtype(torch::kFloat32));
    if (total_groups == 0) {
        return {x_i8, x_scales};
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (x_c.scalar_type() == torch::kFloat32) {
        launch_quantize_rotated_i8_typed<float>(
            x_c.data_ptr<float>(),
            x_i8.data_ptr<int8_t>(),
            x_scales.data_ptr<float>(),
            total_groups, subspace_dim, stream);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        launch_quantize_rotated_i8_typed<__half>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            x_i8.data_ptr<int8_t>(),
            x_scales.data_ptr<float>(),
            total_groups, subspace_dim, stream);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        launch_quantize_rotated_i8_typed<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            x_i8.data_ptr<int8_t>(),
            x_scales.data_ptr<float>(),
            total_groups, subspace_dim, stream);
    } else {
        TORCH_CHECK(false, "x_rot must be float32, float16, or bfloat16");
    }

    return {x_i8, x_scales};
}

// Kernel 3: mate_cuda_signed_fwht_i8
//   - Single-launch 1-warp-per-group fused zero-pad (col >= in_features) +
//     signs_in + in-register butterfly FWHT (1 / sqrt(subspace_dim)) +
//     per-group symmetric INT8 quantization (0 SMEM, zero F.pad).

__device__ __forceinline__ float imma_load_sign(
    const void* __restrict__ signs_ptr, int col, int sign_dtype_code) {
    if (sign_dtype_code == -1) {
        return static_cast<float>(reinterpret_cast<const int8_t*>(signs_ptr)[col]);
    }
    return mate_v3::v3_load_typed(signs_ptr, col, sign_dtype_code);
}

template <typename InT, int SUBSPACE_DIM>
__global__ void signed_fwht_i8_kernel(
    const InT* __restrict__ x_in,
    const void* __restrict__ signs_in,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scales,
    int64_t total_groups,
    int n_groups,
    int in_features,
    int sign_dtype_code) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_blk = tid >> 5;
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const int64_t grp =
        static_cast<int64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    if (grp >= total_groups) {
        return;
    }

    const int64_t m = grp / n_groups;
    const int g = static_cast<int>(grp - m * n_groups);
    const int col_base = g * SUBSPACE_DIM;
    const int64_t in_row_off = m * static_cast<int64_t>(in_features);
    const int64_t out_base = grp * SUBSPACE_DIM;

    if constexpr (SUBSPACE_DIM == 64) {
        const int c0 = col_base + lane * 2;
        const int c1 = c0 + 1;
        float v0 = (c0 < in_features)
            ? (mate_v3::v3_to_f32(x_in[in_row_off + c0]) *
               imma_load_sign(signs_in, c0, sign_dtype_code))
            : 0.0f;
        float v1 = (c1 < in_features)
            ? (mate_v3::v3_to_f32(x_in[in_row_off + c1]) *
               imma_load_sign(signs_in, c1, sign_dtype_code))
            : 0.0f;

        mate_v3::v3_fwht_64(v0, v1, lane);

        float amax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
        }
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        const char2 packed_q = make_char2(
            imma_quant_elem_i8(v0, inv),
            imma_quant_elem_i8(v1, inv));
        reinterpret_cast<char2*>(x_i8 + out_base)[lane] = packed_q;
        if (lane == 0) {
            x_scales[grp] = sc;
        }
    } else {
        const int c0 = col_base + lane * 4;
        const int c1 = c0 + 1;
        const int c2 = c0 + 2;
        const int c3 = c0 + 3;
        float v0 = (c0 < in_features)
            ? (mate_v3::v3_to_f32(x_in[in_row_off + c0]) *
               imma_load_sign(signs_in, c0, sign_dtype_code))
            : 0.0f;
        float v1 = (c1 < in_features)
            ? (mate_v3::v3_to_f32(x_in[in_row_off + c1]) *
               imma_load_sign(signs_in, c1, sign_dtype_code))
            : 0.0f;
        float v2 = (c2 < in_features)
            ? (mate_v3::v3_to_f32(x_in[in_row_off + c2]) *
               imma_load_sign(signs_in, c2, sign_dtype_code))
            : 0.0f;
        float v3 = (c3 < in_features)
            ? (mate_v3::v3_to_f32(x_in[in_row_off + c3]) *
               imma_load_sign(signs_in, c3, sign_dtype_code))
            : 0.0f;

        mate_v3::v3_fwht_128(v0, v1, v2, v3, lane);

        float amax = fmaxf(
            fmaxf(fabsf(v0), fabsf(v1)),
            fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
        }
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        const char4 packed_q = make_char4(
            imma_quant_elem_i8(v0, inv),
            imma_quant_elem_i8(v1, inv),
            imma_quant_elem_i8(v2, inv),
            imma_quant_elem_i8(v3, inv));
        reinterpret_cast<char4*>(x_i8 + out_base)[lane] = packed_q;
        if (lane == 0) {
            x_scales[grp] = sc;
        }
    }
}

template <typename InT>
static inline void launch_signed_fwht_i8_typed(
    const InT* x_ptr,
    const void* signs_ptr,
    int8_t* i8_ptr,
    float* sc_ptr,
    int64_t total_groups,
    int n_groups,
    int in_features,
    int sign_dtype_code,
    int64_t subspace_dim,
    cudaStream_t stream) {
    const int threads = (total_groups <= 256) ? 64 : 128;
    const int warps_per_blk = threads >> 5;
    const int grid =
        static_cast<int>((total_groups + warps_per_blk - 1) / warps_per_blk);
    if (subspace_dim == 128) {
        signed_fwht_i8_kernel<InT, 128><<<grid, threads, 0, stream>>>(
            x_ptr, signs_ptr, i8_ptr, sc_ptr,
            total_groups, n_groups, in_features, sign_dtype_code);
    } else {
        signed_fwht_i8_kernel<InT, 64><<<grid, threads, 0, stream>>>(
            x_ptr, signs_ptr, i8_ptr, sc_ptr,
            total_groups, n_groups, in_features, sign_dtype_code);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline std::tuple<torch::Tensor, torch::Tensor> mate_cuda_signed_fwht_i8(
    torch::Tensor x,
    torch::Tensor signs_in,
    int64_t padded_in,
    int64_t subspace_dim) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(signs_in.is_cuda(), "signs_in must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 2, "x must be at least 2D");
    TORCH_CHECK(subspace_dim == 64 || subspace_dim == 128,
                "subspace_dim must be 64 or 128");
    const int64_t in_features = x.size(-1);
    TORCH_CHECK(in_features > 0 && padded_in >= in_features &&
                (padded_in % subspace_dim) == 0,
                "padded_in must be >= in_features and divisible by subspace_dim");
    TORCH_CHECK(signs_in.numel() >= padded_in,
                "signs_in length must be at least padded_in");

    int sign_dtype_code = -1;
    if (signs_in.scalar_type() == torch::kChar) {
        sign_dtype_code = -1;
    } else if (signs_in.scalar_type() == torch::kFloat32 ||
               signs_in.scalar_type() == torch::kFloat16 ||
               signs_in.scalar_type() == torch::kBFloat16) {
        sign_dtype_code = mate_v3::v3_scalar_type_to_code(signs_in.scalar_type());
    } else {
        TORCH_CHECK(false, "signs_in must be int8, float32, float16, or bfloat16");
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto s_c = signs_in.contiguous();

    const int64_t batch_m = x_c.numel() / in_features;
    const int64_t n_groups = padded_in / subspace_dim;
    const int64_t total_groups = batch_m * n_groups;

    std::vector<int64_t> i8_sizes(x_c.sizes().begin(), x_c.sizes().end());
    i8_sizes.back() = padded_in;
    std::vector<int64_t> sc_sizes(x_c.sizes().begin(), x_c.sizes().end());
    sc_sizes.back() = n_groups;

    auto x_i8 = torch::empty(i8_sizes, x_c.options().dtype(torch::kChar));
    auto x_scales = torch::empty(sc_sizes, x_c.options().dtype(torch::kFloat32));
    if (total_groups == 0) {
        return {x_i8, x_scales};
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (x_c.scalar_type() == torch::kFloat32) {
        launch_signed_fwht_i8_typed<float>(
            x_c.data_ptr<float>(),
            s_c.data_ptr(),
            x_i8.data_ptr<int8_t>(),
            x_scales.data_ptr<float>(),
            total_groups,
            static_cast<int>(n_groups),
            static_cast<int>(in_features),
            sign_dtype_code,
            subspace_dim,
            stream);
    } else if (x_c.scalar_type() == torch::kFloat16) {
        launch_signed_fwht_i8_typed<__half>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            s_c.data_ptr(),
            x_i8.data_ptr<int8_t>(),
            x_scales.data_ptr<float>(),
            total_groups,
            static_cast<int>(n_groups),
            static_cast<int>(in_features),
            sign_dtype_code,
            subspace_dim,
            stream);
    } else if (x_c.scalar_type() == torch::kBFloat16) {
        launch_signed_fwht_i8_typed<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            s_c.data_ptr(),
            x_i8.data_ptr<int8_t>(),
            x_scales.data_ptr<float>(),
            total_groups,
            static_cast<int>(n_groups),
            static_cast<int>(in_features),
            sign_dtype_code,
            subspace_dim,
            stream);
    } else {
        TORCH_CHECK(false, "x must be float32, float16, or bfloat16");
    }

    return {x_i8, x_scales};
}

}  // namespace mate_imma_m8
