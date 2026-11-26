// High-bandwidth E8 decode attention v3 (separate compilation unit for parallel ninja builds).
// Key optimizations over v2:
//   - Warp-coalesced 32-bit LDG + __shfl_sync + __funnelshift_r unpacking (1 LDG.U32 per warp
//     instead of 5-6 unaligned byte loads per lane)
//   - Bit-packed pure-ALU power-of-2 E8 coset decoding for Q=4 (M=8) and Q=8 (M=16):
//     zero integer division, zero local-memory spills, zero 512 KB L2 LUT thrashing
//   - Register-resident query vectors (G_TILE=2) or float4 LDS (G_TILE=4), 256 threads/CTA,
//     exp2f single-instruction SFU softmax, warp-uniform softmax-tail V-skip, and split-KV
//     occupancy scaling across all context lengths (128..64K+).

#include "loom_e8_v3.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace loom_e8_v3 {

static constexpr int E8_V3_THREADS = 256;
static constexpr float E8_V3_LOG2E = 1.44269504088896340736f;
static constexpr float E8_V3_VSKIP_THRESH_LOG2 = -16.591f;  // -11.5 * log2(e)

__device__ __forceinline__ float e8v3_load_rms(
    const void* __restrict__ ptr, int64_t idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

static inline int e8v3_dtype_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported rms dtype (expected float32, float16, or bfloat16)");
    return 0;
}

__device__ __forceinline__ uint32_t e8v3_ldg_u32(const uint32_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    uint32_t out;
    asm("ld.global.nc.u32 %0, [%1];\n" : "=r"(out) : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t e8v3_funnelshift_r(
    uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, shift);
#else
    shift &= 31u;
    return (shift == 0u) ? lo : ((lo >> shift) | (hi << (32u - shift)));
#endif
}

__device__ __forceinline__ uint32_t e8v3_load_u16_le(
    const uint8_t* __restrict__ p, int off) {
    return static_cast<uint32_t>(p[off]) | (static_cast<uint32_t>(p[off + 1]) << 8);
}

__device__ __forceinline__ uint32_t e8v3_load_u24_le(
    const uint8_t* __restrict__ p, int off) {
    return static_cast<uint32_t>(p[off])
         | (static_cast<uint32_t>(p[off + 1]) << 8)
         | (static_cast<uint32_t>(p[off + 2]) << 16);
}

__device__ __forceinline__ uint32_t e8v3_load_u32_le(
    const uint8_t* __restrict__ p, int off) {
    return static_cast<uint32_t>(p[off])
         | (static_cast<uint32_t>(p[off + 1]) << 8)
         | (static_cast<uint32_t>(p[off + 2]) << 16)
         | (static_cast<uint32_t>(p[off + 3]) << 24);
}

// ---------------------------------------------------------------------------
// Warp-level FWHT + SO(4) rotation helpers (matching loom_kv_v2.cuh exactly)
// ---------------------------------------------------------------------------

template <bool INVERSE>
__device__ __forceinline__ void e8v3_apply_so4_4(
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
__device__ __forceinline__ void e8v3_fwht_warp_4(
    float& v0, float& v1, float& v2, float& v3, int lane, float inv_sqrt_d) {
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;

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

__device__ __forceinline__ void e8v3_fwht_warp_8(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7,
    int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    const float a4 = v4 + v5, a5 = v4 - v5;
    const float a6 = v6 + v7, a7 = v6 - v7;

    const float b0 = a0 + a2, b2 = a0 - a2;
    const float b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6;
    const float b5 = a5 + a7, b7 = a5 - a7;

    v0 = b0 + b4; v4 = b0 - b4;
    v1 = b1 + b5; v5 = b1 - b5;
    v2 = b2 + b6; v6 = b2 - b6;
    v3 = b3 + b7; v7 = b3 - b7;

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
    v0 *= INV_SQRT_256; v1 *= INV_SQRT_256; v2 *= INV_SQRT_256; v3 *= INV_SQRT_256;
    v4 *= INV_SQRT_256; v5 *= INV_SQRT_256; v6 *= INV_SQRT_256; v7 *= INV_SQRT_256;
}

template <bool INVERSE>
__device__ __forceinline__ void e8v3_warp_rotate_smem(
    float* __restrict__ vec_smem,
    const float4* __restrict__ quats_head_f4,
    int dim,
    int lane) {
    if (dim == 64) {
        const bool active = (lane < 16);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float4 ql = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
            v0 = r.x; v1 = r.y; v2 = r.z; v3 = r.w;
            ql = quats_head_f4[lane * 2 + 0];
            qr = quats_head_f4[lane * 2 + 1];
        }
        constexpr float INV_SQRT_64 = 0.125f;
        if constexpr (!INVERSE) {
            e8v3_fwht_warp_4<8>(v0, v1, v2, v3, lane, INV_SQRT_64);
            e8v3_apply_so4_4<false>(v0, v1, v2, v3, ql, qr);
        } else {
            e8v3_apply_so4_4<true>(v0, v1, v2, v3, ql, qr);
            e8v3_fwht_warp_4<8>(v0, v1, v2, v3, lane, INV_SQRT_64);
        }
        if (active) {
            reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
        }
    } else if (dim == 128) {
        const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
        float v0 = r.x, v1 = r.y, v2 = r.z, v3 = r.w;
        const float4 ql = quats_head_f4[lane * 2 + 0];
        const float4 qr = quats_head_f4[lane * 2 + 1];
        constexpr float INV_SQRT_128 = 0.08838834764831845f;
        if constexpr (!INVERSE) {
            e8v3_fwht_warp_4<16>(v0, v1, v2, v3, lane, INV_SQRT_128);
            e8v3_apply_so4_4<false>(v0, v1, v2, v3, ql, qr);
        } else {
            e8v3_apply_so4_4<true>(v0, v1, v2, v3, ql, qr);
            e8v3_fwht_warp_4<16>(v0, v1, v2, v3, lane, INV_SQRT_128);
        }
        reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
    } else if (dim == 256) {
        float4* f4 = reinterpret_cast<float4*>(vec_smem);
        const float4 r0 = f4[lane * 2 + 0];
        const float4 r1 = f4[lane * 2 + 1];
        float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
        float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
        const float4 ql0 = quats_head_f4[lane * 4 + 0];
        const float4 qr0 = quats_head_f4[lane * 4 + 1];
        const float4 ql1 = quats_head_f4[lane * 4 + 2];
        const float4 qr1 = quats_head_f4[lane * 4 + 3];
        if constexpr (!INVERSE) {
            e8v3_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            e8v3_apply_so4_4<false>(v0, v1, v2, v3, ql0, qr0);
            e8v3_apply_so4_4<false>(v4, v5, v6, v7, ql1, qr1);
        } else {
            e8v3_apply_so4_4<true>(v0, v1, v2, v3, ql0, qr0);
            e8v3_apply_so4_4<true>(v4, v5, v6, v7, ql1, qr1);
            e8v3_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        }
        f4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
        f4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
    }
}

// ---------------------------------------------------------------------------
// Zero-spill bit-packed D8 / E8 coset residual decoder (2 uint32 regs per candidate)
// ---------------------------------------------------------------------------

template <int Q_MOD>
__device__ __forceinline__ int e8v3_d8_packed(
    int u0, int u1, int u2, int u3, int u4, int u5, int u6, int u7,
    uint32_t& out_lo, uint32_t& out_hi) {
    constexpr int M = 2 * Q_MOD;
    constexpr int BIAS = 4 * M;
    constexpr bool IS_POW2 = (Q_MOD == 4 || Q_MOD == 8);
    constexpr int SHIFT = (Q_MOD == 4) ? 3 : 4;
    constexpr int MASK = M - 1;

    int parity = 0;
    int best_ad = -1;
    int best_i = 0;
    int best_diff = 0;
    int d_norm = 0;
    uint32_t lo = 0u;
    uint32_t hi = 0u;

    auto step_coord = [&](int u, int idx) __attribute__((always_inline)) {
        const uint32_t pos = static_cast<uint32_t>(u + BIAS);
        int q_u;
        int rem;
        if constexpr (IS_POW2) {
            q_u = static_cast<int>(pos >> SHIFT);
            rem = static_cast<int>(pos & static_cast<uint32_t>(MASK));
        } else {
            const uint32_t q_tmp = pos / static_cast<uint32_t>(M);
            q_u = static_cast<int>(q_tmp);
            rem = static_cast<int>(pos - q_tmp * static_cast<uint32_t>(M));
        }
        const int round_up = (rem > Q_MOD || (rem == Q_MOD && (q_u & 1) != 0)) ? 1 : 0;
        parity ^= (q_u ^ round_up);
        const int diff = rem - (round_up ? M : 0);
        d_norm += diff * diff;
        const int ad = (diff < 0) ? -diff : diff;
        if (ad > best_ad) {
            best_ad = ad;
            best_i = idx;
            best_diff = diff;
        }
        const uint32_t b = static_cast<uint32_t>(diff & 0xFF);
        if (idx < 4) {
            lo |= (b << (idx * 8));
        } else {
            hi |= (b << ((idx - 4) * 8));
        }
    };

    step_coord(u0, 0);
    step_coord(u1, 1);
    step_coord(u2, 2);
    step_coord(u3, 3);
    step_coord(u4, 4);
    step_coord(u5, 5);
    step_coord(u6, 6);
    step_coord(u7, 7);

    if ((parity & 1) != 0) {
        const int new_val = best_diff + ((best_diff >= 0) ? -M : M);
        const uint32_t nb = static_cast<uint32_t>(new_val & 0xFF);
        if (best_i < 4) {
            const uint32_t sh = static_cast<uint32_t>(best_i << 3);
            lo = (lo & ~(0xFFu << sh)) | (nb << sh);
        } else {
            const uint32_t sh = static_cast<uint32_t>((best_i - 4) << 3);
            hi = (hi & ~(0xFFu << sh)) | (nb << sh);
        }
        d_norm += M * M - 2 * M * best_ad;
    }

    out_lo = lo;
    out_hi = hi;
    return d_norm;
}

template <int Q_MOD>
__device__ __forceinline__ void e8v3_decode_e8_block(
    uint32_t code,
    float scale,
    float out[8]) {
    int d0, d1, d2, d3, d4, d5, d6, d7;
    if constexpr (Q_MOD == 4) {
        d0 = static_cast<int>(code & 3u);
        d1 = static_cast<int>((code >> 2) & 3u);
        d2 = static_cast<int>((code >> 4) & 3u);
        d3 = static_cast<int>((code >> 6) & 3u);
        d4 = static_cast<int>((code >> 8) & 3u);
        d5 = static_cast<int>((code >> 10) & 3u);
        d6 = static_cast<int>((code >> 12) & 3u);
        d7 = static_cast<int>((code >> 14) & 3u);
    } else if constexpr (Q_MOD == 8) {
        d0 = static_cast<int>(code & 7u);
        d1 = static_cast<int>((code >> 3) & 7u);
        d2 = static_cast<int>((code >> 6) & 7u);
        d3 = static_cast<int>((code >> 9) & 7u);
        d4 = static_cast<int>((code >> 12) & 7u);
        d5 = static_cast<int>((code >> 15) & 7u);
        d6 = static_cast<int>((code >> 18) & 7u);
        d7 = static_cast<int>((code >> 21) & 7u);
    } else if constexpr (Q_MOD == 6) {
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
    } else {
        // Q_MOD == 12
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
    }

    uint32_t w_lo = 0u;
    uint32_t w_hi = 0u;
    {
        const int w0 = 4 * d0 - 2 * d1 + d7;
        const int w1 = 2 * (d1 - d2) + d7;
        const int w2 = 2 * (d2 - d3) + d7;
        const int w3 = 2 * (d3 - d4) + d7;
        const int w4 = 2 * (d4 - d5) + d7;
        const int w5 = 2 * (d5 - d6) + d7;
        const int w6 = 2 * d6 + d7;
        const int w7 = d7;

        uint32_t r0_lo, r0_hi, r1_lo, r1_hi;
        const int d_norm0 = e8v3_d8_packed<Q_MOD>(
            w0, w1, w2, w3, w4, w5, w6, w7, r0_lo, r0_hi);
        const int d_norm1 = e8v3_d8_packed<Q_MOD>(
            w0 - Q_MOD, w1 - Q_MOD, w2 - Q_MOD, w3 - Q_MOD,
            w4 - Q_MOD, w5 - Q_MOD, w6 - Q_MOD, w7 - Q_MOD,
            r1_lo, r1_hi);

        const bool use0 = (d_norm0 <= d_norm1);
        w_lo = use0 ? r0_lo : r1_lo;
        w_hi = use0 ? r0_hi : r1_hi;
    }

    const float half_scale = 0.5f * scale;
    out[0] = static_cast<float>(static_cast<int8_t>(w_lo & 0xFFu)) * half_scale;
    out[1] = static_cast<float>(static_cast<int8_t>((w_lo >> 8) & 0xFFu)) * half_scale;
    out[2] = static_cast<float>(static_cast<int8_t>((w_lo >> 16) & 0xFFu)) * half_scale;
    out[3] = static_cast<float>(static_cast<int8_t>((w_lo >> 24) & 0xFFu)) * half_scale;
    out[4] = static_cast<float>(static_cast<int8_t>(w_hi & 0xFFu)) * half_scale;
    out[5] = static_cast<float>(static_cast<int8_t>((w_hi >> 8) & 0xFFu)) * half_scale;
    out[6] = static_cast<float>(static_cast<int8_t>((w_hi >> 16) & 0xFFu)) * half_scale;
    out[7] = static_cast<float>(static_cast<int8_t>((w_hi >> 24) & 0xFFu)) * half_scale;
}

// ---------------------------------------------------------------------------
// Warp-coalesced 1-LDG.U32 E8 block unpacker (all 32 lanes cooperate)
// ---------------------------------------------------------------------------

template <int BPB>
__device__ __forceinline__ void e8v3_unpack_warp(
    const uint8_t* __restrict__ head_ptr,
    int t_warp,
    int t,
    int t_end,
    int toks_per_warp,
    int tok_in_warp,
    int blk,
    int n_blocks,
    int bpv,
    int lane,
    uint32_t& code_out,
    int& beta_idx_out) {
    const uint8_t* warp_base = head_ptr + static_cast<int64_t>(t_warp) * bpv;
    const bool fast_u32 = (t_warp + toks_per_warp <= t_end)
        && ((reinterpret_cast<uintptr_t>(warp_base) & 3u) == 0u)
        && (bpv * toks_per_warp == BPB * 4);

    if (fast_u32) {
        const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(warp_base);
        const uint32_t w = (lane < BPB) ? e8v3_ldg_u32(base_u32 + lane) : 0u;
        const int tok_byte_base = tok_in_warp * bpv;

        if constexpr (BPB == 27) {
            const int c_off = tok_byte_base + blk * 3;
            const int u0 = c_off >> 2;
            const int u1 = (u0 + 1 < 27) ? (u0 + 1) : u0;
            const uint32_t sh = static_cast<uint32_t>((c_off & 3) << 3);
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w, u0);
            const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w, u1);
            code_out = e8v3_funnelshift_r(lo, hi, sh) & 0xFFFFFFu;

            const int b_off = tok_byte_base + n_blocks * 3 + (blk >> 3) * 3;
            const int bu0 = b_off >> 2;
            const int bu1 = (bu0 + 1 < 27) ? (bu0 + 1) : bu0;
            const uint32_t bsh = static_cast<uint32_t>((b_off & 3) << 3);
            const uint32_t blo = __shfl_sync(0xFFFFFFFFu, w, bu0);
            const uint32_t bhi = __shfl_sync(0xFFFFFFFFu, w, bu1);
            const uint32_t b24 = e8v3_funnelshift_r(blo, bhi, bsh);
            beta_idx_out = static_cast<int>((b24 >> ((blk & 7) * 3)) & 0x7u);
        } else if constexpr (BPB == 19) {
            const int c_off = tok_byte_base + blk * 2;
            const int u0 = c_off >> 2;
            const int u1 = (u0 + 1 < 19) ? (u0 + 1) : u0;
            const uint32_t sh = static_cast<uint32_t>((c_off & 3) << 3);
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w, u0);
            const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w, u1);
            code_out = e8v3_funnelshift_r(lo, hi, sh) & 0xFFFFu;

            const int b_off = tok_byte_base + n_blocks * 2 + (blk >> 3) * 3;
            const int bu0 = b_off >> 2;
            const int bu1 = (bu0 + 1 < 19) ? (bu0 + 1) : bu0;
            const uint32_t bsh = static_cast<uint32_t>((b_off & 3) << 3);
            const uint32_t blo = __shfl_sync(0xFFFFFFFFu, w, bu0);
            const uint32_t bhi = __shfl_sync(0xFFFFFFFFu, w, bu1);
            const uint32_t b24 = e8v3_funnelshift_r(blo, bhi, bsh);
            beta_idx_out = static_cast<int>((b24 >> ((blk & 7) * 3)) & 0x7u);
        } else if constexpr (BPB == 24) {
            const int c_off = tok_byte_base + blk * 3;
            const int u0 = c_off >> 2;
            const int u1 = (u0 + 1 < 24) ? (u0 + 1) : u0;
            const uint32_t sh = static_cast<uint32_t>((c_off & 3) << 3);
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w, u0);
            const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w, u1);
            const uint32_t word = e8v3_funnelshift_r(lo, hi, sh) & 0xFFFFFFu;
            code_out = word & 0x1FFFFFu;
            beta_idx_out = static_cast<int>((word >> 21) & 0x7u);
        } else if constexpr (BPB == 16) {
            const int c_off = tok_byte_base + blk * 2;
            const int u0 = c_off >> 2;
            const uint32_t sh = static_cast<uint32_t>((c_off & 3) << 3);
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w, u0);
            code_out = (lo >> sh) & 0xFFFFu;
            beta_idx_out = 0;
        } else if constexpr (BPB == 32) {
            const int u0 = (tok_byte_base + blk * 4) >> 2;
            const uint32_t word = __shfl_sync(0xFFFFFFFFu, w, u0);
            code_out = word & 0x1FFFFFFFu;
            beta_idx_out = static_cast<int>((word >> 29) & 0x7u);
        }
        return;
    }

    // Tail or unaligned fallback (executes at most once on final partial warp).
    if (t < t_end) {
        const uint8_t* row = head_ptr + static_cast<int64_t>(t) * bpv;
        if constexpr (BPB == 27) {
            code_out = e8v3_load_u24_le(row, blk * 3);
            const uint32_t b24 = e8v3_load_u24_le(row, n_blocks * 3 + (blk >> 3) * 3);
            beta_idx_out = static_cast<int>((b24 >> ((blk & 7) * 3)) & 0x7u);
        } else if constexpr (BPB == 19) {
            code_out = e8v3_load_u16_le(row, blk * 2);
            const uint32_t b24 = e8v3_load_u24_le(row, n_blocks * 2 + (blk >> 3) * 3);
            beta_idx_out = static_cast<int>((b24 >> ((blk & 7) * 3)) & 0x7u);
        } else if constexpr (BPB == 24) {
            const uint32_t word = e8v3_load_u24_le(row, blk * 3);
            code_out = word & 0x1FFFFFu;
            beta_idx_out = static_cast<int>((word >> 21) & 0x7u);
        } else if constexpr (BPB == 16) {
            code_out = e8v3_load_u16_le(row, blk * 2);
            beta_idx_out = 0;
        } else if constexpr (BPB == 32) {
            const uint32_t word = e8v3_load_u32_le(row, blk * 4);
            code_out = word & 0x1FFFFFFFu;
            beta_idx_out = static_cast<int>((word >> 29) & 0x7u);
        }
    } else {
        code_out = 0u;
        beta_idx_out = 0;
    }
}

// ---------------------------------------------------------------------------
// Core E8 v3 single-token decode kernel (M_Q == 1, G_TILE in {1, 2, 4})
// ---------------------------------------------------------------------------

template <int Q_K, int BPB_K, int Q_V, int BPB_V, int G_TILE>
__global__ void __launch_bounds__(E8_V3_THREADS, (G_TILE <= 2 ? 4 : 3))
e8_decode_attn_v3_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const void* __restrict__ k_rms,
    const uint8_t* __restrict__ v_packed,
    const void* __restrict__ v_rms,
    const float* __restrict__ betas_k,
    const float* __restrict__ betas_v,
    const float4* __restrict__ quats_k_f4,
    const float4* __restrict__ quats_v_f4,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ pos_ptr,
    float* __restrict__ out_or_partial,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_seq_len,
    int dim,
    int bpv_k,
    int bpv_v,
    int k_rms_dtype,
    int v_rms_dtype,
    int seq_len_is_i64,
    int pos_is_provided,
    int pos_is_i64,
    int num_splits,
    float attn_scale_log2) {
    const int gx = static_cast<int>(blockIdx.x);
    const int kvh = gx / n_g_tiles;
    const int g_tile_id = gx - kvh * n_g_tiles;
    const int g_base = g_tile_id * G_TILE;
    int g_cnt = gqa_ratio - g_base;
    if (g_cnt > G_TILE) g_cnt = G_TILE;

    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int lanes_per_tok = (dim == 64) ? 8 : ((dim == 128) ? 16 : 32);
    const int toks_per_warp = 32 / lanes_per_tok;
    const int n_toks = E8_V3_THREADS / lanes_per_tok;
    const int grp = tid / lanes_per_tok;
    const int blk = tid & (lanes_per_tok - 1);
    const int tok_in_warp = lane / lanes_per_tok;
    const int n_blocks = dim >> 3;

    const int64_t raw_seq = seq_len_is_i64
        ? reinterpret_cast<const int64_t*>(seq_len_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[0]);
    const int seq_len = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));

    const int start_pos = pos_is_provided
        ? static_cast<int>(pos_is_i64
            ? reinterpret_cast<const int64_t*>(pos_ptr)[0]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0]))
        : (seq_len - 1);

    const int causal_limit = start_pos + 1;
    const int eff_seq = (seq_len < causal_limit)
        ? seq_len
        : ((causal_limit > 0) ? causal_limit : 0);

    // Align split boundaries to toks_per_warp so warp base pointers stay 4-byte aligned.
    const int align_mask = ~(toks_per_warp - 1);
    const int raw_start = static_cast<int>(
        (static_cast<int64_t>(eff_seq) * split_id) / num_splits);
    const int raw_end = static_cast<int>(
        (static_cast<int64_t>(eff_seq) * (split_id + 1)) / num_splits);
    const int t_start = (split_id == 0) ? 0 : (raw_start & align_mask);
    const int t_end = (split_id + 1 == num_splits) ? eff_seq : (raw_end & align_mask);

    // Empty split fast exit
    if (t_start >= t_end) {
        for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
            const int64_t q_slot =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
            if (num_splits == 1) {
                float* dst = out_or_partial + q_slot * dim;
                for (int d = tid; d < dim; d += E8_V3_THREADS) {
                    dst[d] = 0.0f;
                }
            } else {
                const int64_t slot = q_slot * num_splits + split_id;
                if (tid == 0) {
                    partial_m[slot] = -1e30f;
                    partial_l[slot] = 0.0f;
                }
                float* dst = out_or_partial + slot * dim;
                for (int d = tid; d < dim; d += E8_V3_THREADS) {
                    dst[d] = 0.0f;
                }
            }
        }
        return;
    }

    const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
    const uint8_t* kp_head =
        k_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * bpv_k;
    const uint8_t* vp_head =
        v_packed + kv_head_idx * static_cast<int64_t>(max_seq_len) * bpv_v;
    const int64_t rms_head_off = kv_head_idx * static_cast<int64_t>(max_seq_len);

    const int q_stride_f4 = (dim >> 1);
    const float4* qk_head = (quats_k_f4 != nullptr)
        ? (quats_k_f4 + static_cast<int64_t>(kvh) * q_stride_f4)
        : nullptr;
    const float4* qv_head = (quats_v_f4 != nullptr)
        ? (quats_v_f4 + static_cast<int64_t>(kvh) * q_stride_f4)
        : nullptr;

    __shared__ float sh_betas_k[8];
    __shared__ float sh_betas_v[8];
    __shared__ float sh_q[G_TILE * 256];
    __shared__ float sh_acc[E8_V3_THREADS * 8];
    __shared__ float sh_m[32];
    __shared__ float sh_l[32];
    __shared__ float sh_w[32];

    if (tid < 8) {
        sh_betas_k[tid] = betas_k[tid];
        sh_betas_v[tid] = betas_v[tid];
    }

    for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
        const int64_t q_slot =
            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
        const float* src_q = q_in + q_slot * dim;
        float* dst_sh = sh_q + g_loc * dim;
        for (int d = tid; d < dim; d += E8_V3_THREADS) {
            dst_sh[d] = src_q[d];
        }
    }
    __syncthreads();

    if (qk_head != nullptr) {
        if (warp_id < g_cnt) {
            e8v3_warp_rotate_smem<false>(sh_q + warp_id * dim, qk_head, dim, lane);
        }
        __syncthreads();
    }

    float acc[G_TILE][8];
    float m_p[G_TILE];
    float l_p[G_TILE];
    #pragma unroll
    for (int p = 0; p < G_TILE; ++p) {
        m_p[p] = -1e30f;
        l_p[p] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[p][i] = 0.0f;
        }
    }

    // SM120 N64/N64 Register Recycling scope: q_reg expires before intra-CTA merge,
    // and K-stage registers expire before V-stage E8 decode.
    {
        float q_reg[(G_TILE <= 2) ? G_TILE : 1][8];
        if constexpr (G_TILE <= 2) {
            #pragma unroll
            for (int g_loc = 0; g_loc < G_TILE; ++g_loc) {
                if (g_loc < g_cnt) {
                    const float4* qf4 =
                        reinterpret_cast<const float4*>(sh_q + g_loc * dim + blk * 8);
                    const float4 q0 = qf4[0];
                    const float4 q1 = qf4[1];
                    q_reg[g_loc][0] = q0.x; q_reg[g_loc][1] = q0.y;
                    q_reg[g_loc][2] = q0.z; q_reg[g_loc][3] = q0.w;
                    q_reg[g_loc][4] = q1.x; q_reg[g_loc][5] = q1.y;
                    q_reg[g_loc][6] = q1.z; q_reg[g_loc][7] = q1.w;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) q_reg[g_loc][i] = 0.0f;
                }
            }
        }

        // Main token streaming loop: ZERO __syncthreads(), coalesced 1-LDG.U32 warp loads,
        // bit-packed pure-ALU E8 decode, single-instruction exp2f softmax.
        for (int t_base = t_start; t_base < t_end; t_base += n_toks) {
            const int t_warp = t_base + warp_id * toks_per_warp;
            const int t = t_base + grp;
            const bool active_t = (t < t_end);

            float score[G_TILE];
            bool need_v = false;

            // Scoped K-phase: code_k, bi_k, k_mult, kv8 expire before V decode.
            {
                uint32_t code_k = 0u;
                int bi_k = 0;
                e8v3_unpack_warp<BPB_K>(
                    kp_head, t_warp, t, t_end, toks_per_warp, tok_in_warp,
                    blk, n_blocks, bpv_k, lane, code_k, bi_k);

                float kv8[8];
                if (active_t) {
                    e8v3_decode_e8_block<Q_K>(code_k, sh_betas_k[bi_k], kv8);
                }

                const float k_mult = active_t
                    ? (e8v3_load_rms(k_rms, rms_head_off + t, k_rms_dtype) * attn_scale_log2)
                    : 0.0f;

                #pragma unroll
                for (int p = 0; p < G_TILE; ++p) {
                    float dot = 0.0f;
                    if (active_t && p < g_cnt) {
                        if constexpr (G_TILE <= 2) {
                            dot = q_reg[p][0] * kv8[0];
                            dot = fmaf(q_reg[p][1], kv8[1], dot);
                            dot = fmaf(q_reg[p][2], kv8[2], dot);
                            dot = fmaf(q_reg[p][3], kv8[3], dot);
                            dot = fmaf(q_reg[p][4], kv8[4], dot);
                            dot = fmaf(q_reg[p][5], kv8[5], dot);
                            dot = fmaf(q_reg[p][6], kv8[6], dot);
                            dot = fmaf(q_reg[p][7], kv8[7], dot);
                        } else {
                            const float4* qf4 =
                                reinterpret_cast<const float4*>(sh_q + p * dim + blk * 8);
                            const float4 q0 = qf4[0];
                            const float4 q1 = qf4[1];
                            dot = q0.x * kv8[0];
                            dot = fmaf(q0.y, kv8[1], dot);
                            dot = fmaf(q0.z, kv8[2], dot);
                            dot = fmaf(q0.w, kv8[3], dot);
                            dot = fmaf(q1.x, kv8[4], dot);
                            dot = fmaf(q1.y, kv8[5], dot);
                            dot = fmaf(q1.z, kv8[6], dot);
                            dot = fmaf(q1.w, kv8[7], dot);
                        }
                    }
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    if (lanes_per_tok >= 16) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                    }
                    if (lanes_per_tok >= 32) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                    }
                    const float sc = dot * k_mult;
                    score[p] = sc;
                    if (active_t && p < g_cnt) {
                        if (l_p[p] == 0.0f || (sc - m_p[p]) >= E8_V3_VSKIP_THRESH_LOG2) {
                            need_v = true;
                        }
                    }
                }
            }

            // Scoped V-phase: recycles K-stage registers on SM120.
            if (__any_sync(0xFFFFFFFFu, need_v)) {
                uint32_t code_v = 0u;
                int bi_v = 0;
                e8v3_unpack_warp<BPB_V>(
                    vp_head, t_warp, t, t_end, toks_per_warp, tok_in_warp,
                    blk, n_blocks, bpv_v, lane, code_v, bi_v);

                if (need_v) {
                    float kv8[8];
                    const float v_r = e8v3_load_rms(v_rms, rms_head_off + t, v_rms_dtype);
                    e8v3_decode_e8_block<Q_V>(code_v, sh_betas_v[bi_v] * v_r, kv8);

                    #pragma unroll
                    for (int p = 0; p < G_TILE; ++p) {
                        if (p < g_cnt) {
                            float alpha = 1.0f;
                            float w_exp = 1.0f;
                            if (l_p[p] == 0.0f) {
                                m_p[p] = score[p];
                                l_p[p] = 1.0f;
                                alpha = 0.0f;
                            } else if (score[p] > m_p[p]) {
                                alpha = exp2f(fmaxf(m_p[p] - score[p], -80.0f));
                                m_p[p] = score[p];
                                l_p[p] = l_p[p] * alpha + 1.0f;
                            } else {
                                w_exp = exp2f(fmaxf(score[p] - m_p[p], -80.0f));
                                l_p[p] += w_exp;
                            }
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc[p][i] = fmaf(acc[p][i], alpha, w_exp * kv8[i]);
                            }
                        }
                    }
                }
            }
        }
    }

    // Intra-CTA reduction across n_toks (8, 16, or 32) token groups via Warp-0 shuffle.
    // Unrolled over compile-time G_TILE to keep acc/m_p/l_p strictly in registers (STACK == 0).
    #pragma unroll
    for (int g_loc = 0; g_loc < G_TILE; ++g_loc) {
        if (g_loc >= g_cnt) break;
        const int64_t q_slot =
            static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;

        if (blk == 0) {
            sh_m[grp] = m_p[g_loc];
            sh_l[grp] = l_p[g_loc];
        }
        float* dst_sh = sh_acc + grp * dim + blk * 8;
        reinterpret_cast<float4*>(dst_sh)[0] =
            make_float4(acc[g_loc][0], acc[g_loc][1], acc[g_loc][2], acc[g_loc][3]);
        reinterpret_cast<float4*>(dst_sh)[1] =
            make_float4(acc[g_loc][4], acc[g_loc][5], acc[g_loc][6], acc[g_loc][7]);
        __syncthreads();

        if (tid < 32) {
            const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
            const float my_m = has_g ? sh_m[tid] : -1e30f;
            const float my_l = has_g ? sh_l[tid] : 0.0f;

            float m_blk = my_m;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
            }

            const float my_w = has_g ? exp2f(my_m - m_blk) : 0.0f;
            float l_blk = my_l * my_w;
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, delta);
            }

            if (num_splits == 1) {
                const float inv_l = (l_blk > 0.0f) ? (1.0f / fmaxf(l_blk, 1e-12f)) : 0.0f;
                if (tid < n_toks) {
                    sh_w[tid] = my_w * inv_l;
                }
            } else {
                if (tid < n_toks) {
                    sh_w[tid] = my_w;
                }
                if (tid == 0) {
                    const int64_t slot = q_slot * num_splits + split_id;
                    partial_m[slot] = m_blk;
                    partial_l[slot] = l_blk;
                }
            }
        }
        __syncthreads();

        float* dst_out = (num_splits == 1)
            ? (out_or_partial + q_slot * dim)
            : (out_or_partial + (q_slot * num_splits + split_id) * dim);

        if (num_splits == 1 && qv_head != nullptr) {
            for (int d = tid; d < dim; d += E8_V3_THREADS) {
                float out_val = 0.0f;
                for (int gg = 0; gg < n_toks; ++gg) {
                    out_val = fmaf(sh_acc[gg * dim + d], sh_w[gg], out_val);
                }
                sh_q[d] = out_val;
            }
            __syncthreads();
            if (tid < 32) {
                e8v3_warp_rotate_smem<true>(sh_q, qv_head, dim, lane);
            }
            __syncthreads();
            for (int d = tid; d < dim; d += E8_V3_THREADS) {
                dst_out[d] = sh_q[d];
            }
            __syncthreads();
        } else {
            for (int d = tid; d < dim; d += E8_V3_THREADS) {
                float out_val = 0.0f;
                for (int gg = 0; gg < n_toks; ++gg) {
                    out_val = fmaf(sh_acc[gg * dim + d], sh_w[gg], out_val);
                }
                dst_out[d] = out_val;
            }
            __syncthreads();
        }
    }
}

__global__ void e8_decode_attn_v3_merge_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float4* __restrict__ quats_v_f4,
    float* __restrict__ out_final,
    int n_q_heads,
    int gqa_ratio,
    int num_splits,
    int dim) {
    const int qh = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int kvh = qh / gqa_ratio;
    const int64_t q_slot = static_cast<int64_t>(b) * n_q_heads + qh;
    const float* m_ptr = partial_m + q_slot * num_splits;
    const float* l_ptr = partial_l + q_slot * num_splits;

    __shared__ float sh_w[32];
    __shared__ float sh_out[256];

    if (tid < 32) {
        const bool has_s = (tid < num_splits) && (l_ptr[tid] > 0.0f);
        const float my_m = has_s ? m_ptr[tid] : -1e30f;
        const float my_l = has_s ? l_ptr[tid] : 0.0f;

        float m_tot = my_m;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            m_tot = fmaxf(m_tot, __shfl_xor_sync(0xFFFFFFFFu, m_tot, delta));
        }

        const float my_w = has_s ? exp2f(my_m - m_tot) : 0.0f;
        float l_tot = my_l * my_w;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            l_tot += __shfl_xor_sync(0xFFFFFFFFu, l_tot, delta);
        }

        const float inv_l = (l_tot > 0.0f) ? (1.0f / fmaxf(l_tot, 1e-12f)) : 0.0f;
        sh_w[tid] = my_w * inv_l;
    }
    __syncthreads();

    const float* p_base = partial_out + q_slot * num_splits * dim;
    float* dst = out_final + q_slot * dim;

    if (quats_v_f4 != nullptr) {
        for (int d = tid; d < dim; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                acc = fmaf(p_base[static_cast<int64_t>(s) * dim + d], sh_w[s], acc);
            }
            sh_out[d] = acc;
        }
        __syncthreads();
        if (tid < 32) {
            const float4* qv_head = quats_v_f4 + static_cast<int64_t>(kvh) * (dim >> 1);
            e8v3_warp_rotate_smem<true>(sh_out, qv_head, dim, tid);
        }
        __syncthreads();
        for (int d = tid; d < dim; d += static_cast<int>(blockDim.x)) {
            dst[d] = sh_out[d];
        }
    } else {
        for (int d = tid; d < dim; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                acc = fmaf(p_base[static_cast<int64_t>(s) * dim + d], sh_w[s], acc);
            }
            dst[d] = acc;
        }
    }
}

template <int Q_K, int BPB_K, int Q_V, int BPB_V>
static void dispatch_e8_v3_gtile(
    int g_tile,
    dim3 grid1,
    cudaStream_t stream,
    const float* q_in,
    const uint8_t* k_packed,
    const void* k_rms,
    const uint8_t* v_packed,
    const void* v_rms,
    const float* betas_k,
    const float* betas_v,
    const float4* quats_k_f4,
    const float4* quats_v_f4,
    const void* seq_len_ptr,
    const void* pos_ptr,
    float* stage1_out,
    float* pm_ptr,
    float* pl_ptr,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int n_g_tiles,
    int max_seq_len,
    int dim,
    int bpv_k,
    int bpv_v,
    int k_rms_dtype,
    int v_rms_dtype,
    int seq_is_i64,
    int pos_provided,
    int pos_is_i64,
    int num_splits,
    float scale_log2) {
    if (g_tile == 1) {
        e8_decode_attn_v3_kernel<Q_K, BPB_K, Q_V, BPB_V, 1>
            <<<grid1, E8_V3_THREADS, 0, stream>>>(
                q_in, k_packed, k_rms, v_packed, v_rms, betas_k, betas_v,
                quats_k_f4, quats_v_f4, seq_len_ptr, pos_ptr, stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, bpv_k, bpv_v,
                k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64,
                num_splits, scale_log2);
    } else if (g_tile == 2) {
        e8_decode_attn_v3_kernel<Q_K, BPB_K, Q_V, BPB_V, 2>
            <<<grid1, E8_V3_THREADS, 0, stream>>>(
                q_in, k_packed, k_rms, v_packed, v_rms, betas_k, betas_v,
                quats_k_f4, quats_v_f4, seq_len_ptr, pos_ptr, stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, bpv_k, bpv_v,
                k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64,
                num_splits, scale_log2);
    } else {
        e8_decode_attn_v3_kernel<Q_K, BPB_K, Q_V, BPB_V, 4>
            <<<grid1, E8_V3_THREADS, 0, stream>>>(
                q_in, k_packed, k_rms, v_packed, v_rms, betas_k, betas_v,
                quats_k_f4, quats_v_f4, seq_len_ptr, pos_ptr, stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, n_g_tiles, max_seq_len, dim, bpv_k, bpv_v,
                k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64,
                num_splits, scale_log2);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor loom_cuda_e8_decode_attn_v3(
    torch::Tensor q_in,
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
    double attn_scale,
    c10::optional<torch::Tensor> pos_tensor,
    c10::optional<torch::Tensor> q4_lut,
    c10::optional<torch::Tensor> quats_k,
    c10::optional<torch::Tensor> quats_v,
    c10::optional<torch::Tensor> partial_out_opt,
    c10::optional<torch::Tensor> partial_m_opt,
    c10::optional<torch::Tensor> partial_l_opt,
    int64_t seq_len_hint,
    int64_t max_splits,
    int64_t g_tile_mode) {
    (void)q4_lut;  // Pure-ALU power-of-2 decode avoids 512 KB L2 LUT thrashing.

    TORCH_CHECK(q_in.is_cuda(), "q_in must be CUDA");
    TORCH_CHECK(k_packed.is_cuda() && v_packed.is_cuda(), "k_packed/v_packed must be CUDA");
    TORCH_CHECK(k_rms.is_cuda() && v_rms.is_cuda(), "k_rms/v_rms must be CUDA");
    TORCH_CHECK(betas_k.is_cuda() && betas_v.is_cuda(), "betas must be CUDA");
    TORCH_CHECK(seq_len_tensor.is_cuda() && seq_len_tensor.numel() == 1,
                "seq_len_tensor must be a 1-element CUDA tensor");
    TORCH_CHECK(q_in.scalar_type() == torch::kFloat32, "q_in must be float32");
    TORCH_CHECK(k_packed.scalar_type() == torch::kUInt8 && v_packed.scalar_type() == torch::kUInt8,
                "k_packed/v_packed must be uint8");
    TORCH_CHECK(betas_k.scalar_type() == torch::kFloat32 && betas_v.scalar_type() == torch::kFloat32,
                "betas must be float32");
    TORCH_CHECK(betas_k.numel() >= 8 && betas_v.numel() >= 8, "betas must have at least 8 elements");
    TORCH_CHECK(seq_len_tensor.scalar_type() == torch::kInt64 ||
                seq_len_tensor.scalar_type() == torch::kInt32,
                "seq_len_tensor must be int64 or int32");
    TORCH_CHECK(q_in.dim() == 3 || q_in.dim() == 4,
                "q_in must have shape [B, H_q, D] or [B, H_q, 1, D]");
    TORCH_CHECK(k_packed.dim() == 4 && v_packed.dim() == 4,
                "k_packed/v_packed must have shape [B, H_kv, max_S, BPV]");

    const int64_t batch_sz = q_in.size(0);
    const int64_t n_q_heads = q_in.size(1);
    const int64_t m_q = (q_in.dim() == 4) ? q_in.size(2) : 1;
    const int64_t dim = (q_in.dim() == 4) ? q_in.size(3) : q_in.size(2);
    const int64_t n_kv_heads = k_packed.size(1);
    const int64_t max_seq_len = k_packed.size(2);
    const int64_t bpv_k = k_packed.size(3);
    const int64_t bpv_v = v_packed.size(3);

    TORCH_CHECK(m_q == 1, "e8_decode_attn_v3 requires M_Q == 1");
    TORCH_CHECK(dim == 64 || dim == 128 || dim == 256,
                "e8_decode_attn_v3 requires D in {64, 128, 256}");
    TORCH_CHECK(n_kv_heads > 0 && (n_q_heads % n_kv_heads) == 0,
                "H_q must be divisible by H_kv");
    TORCH_CHECK(k_packed.size(0) == batch_sz && v_packed.size(0) == batch_sz &&
                v_packed.size(1) == n_kv_heads && v_packed.size(2) == max_seq_len,
                "k_packed/v_packed shape mismatch");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.contiguous();
    auto kp_c = k_packed.contiguous();
    auto kr_c = k_rms.contiguous();
    auto vp_c = v_packed.contiguous();
    auto vr_c = v_rms.contiguous();
    auto bk_c = betas_k.contiguous();
    auto bv_c = betas_v.contiguous();
    auto seq_c = seq_len_tensor.contiguous();

    auto out = torch::empty_like(q_c);
    if (batch_sz == 0 || n_q_heads == 0 || max_seq_len == 0) {
        out.zero_();
        return out;
    }

    int pos_provided = 0;
    int pos_is_i64 = 1;
    const void* pos_ptr = nullptr;
    torch::Tensor pos_c;
    if (pos_tensor.has_value() && pos_tensor.value().defined() && pos_tensor.value().numel() > 0) {
        pos_c = pos_tensor.value().contiguous();
        TORCH_CHECK(pos_c.is_cuda() && pos_c.numel() == 1,
                    "pos_tensor must be a 1-element CUDA tensor");
        TORCH_CHECK(pos_c.scalar_type() == torch::kInt64 ||
                    pos_c.scalar_type() == torch::kInt32,
                    "pos_tensor must be int64 or int32");
        pos_provided = 1;
        pos_is_i64 = (pos_c.scalar_type() == torch::kInt64) ? 1 : 0;
        pos_ptr = pos_c.data_ptr();
    }

    const float4* qk_f4 = nullptr;
    torch::Tensor qk_c;
    if (quats_k.has_value() && quats_k.value().defined() && quats_k.value().numel() > 0) {
        qk_c = quats_k.value().contiguous();
        TORCH_CHECK(qk_c.is_cuda() && qk_c.scalar_type() == torch::kFloat32 &&
                    qk_c.numel() == n_kv_heads * (dim / 4) * 8,
                    "quats_k must be float32 with shape [H_kv, D/4, 8]");
        if ((reinterpret_cast<uintptr_t>(qk_c.data_ptr<float>()) & 15u) != 0u) {
            qk_c = qk_c.clone();
        }
        qk_f4 = reinterpret_cast<const float4*>(qk_c.data_ptr<float>());
    }

    const float4* qv_f4 = nullptr;
    torch::Tensor qv_c;
    if (quats_v.has_value() && quats_v.value().defined() && quats_v.value().numel() > 0) {
        qv_c = quats_v.value().contiguous();
        TORCH_CHECK(qv_c.is_cuda() && qv_c.scalar_type() == torch::kFloat32 &&
                    qv_c.numel() == n_kv_heads * (dim / 4) * 8,
                    "quats_v must be float32 with shape [H_kv, D/4, 8]");
        if ((reinterpret_cast<uintptr_t>(qv_c.data_ptr<float>()) & 15u) != 0u) {
            qv_c = qv_c.clone();
        }
        qv_f4 = reinterpret_cast<const float4*>(qv_c.data_ptr<float>());
    }

    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);
    const int k_rms_dtype = e8v3_dtype_to_code(kr_c.scalar_type());
    const int v_rms_dtype = e8v3_dtype_to_code(vr_c.scalar_type());
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    int g_tile = 2;
    if (g_tile_mode == 1 || gqa_ratio == 1) {
        g_tile = 1;
    } else if (g_tile_mode == 4 && gqa_ratio >= 4) {
        g_tile = 4;
    } else if (g_tile_mode == 2) {
        g_tile = 2;
    } else {
        g_tile = (gqa_ratio >= 2) ? 2 : 1;
    }
    const int n_g_tiles = (gqa_ratio + g_tile - 1) / g_tile;

    // Occupancy-aware split-KV across all context lengths (including short T=128..2048).
    int num_splits = 1;
    const int cap_splits = (max_splits < 1) ? 1 : ((max_splits > 32) ? 32 : static_cast<int>(max_splits));
    const int64_t eff_len = (seq_len_hint > 0) ? seq_len_hint : max_seq_len;
    if (cap_splits > 1 && eff_len >= 64) {
        const int64_t base_blocks = batch_sz * n_kv_heads * n_g_tiles;
        const int64_t target_ctas = (eff_len >= 2048) ? 256 : 128;
        num_splits = static_cast<int>((target_ctas + base_blocks - 1) / base_blocks);
        const int max_useful = static_cast<int>((eff_len + 31) / 32);
        if (num_splits > max_useful) num_splits = max_useful;
        if (num_splits > cap_splits) num_splits = cap_splits;
        if (num_splits < 1) num_splits = 1;
    }

    torch::Tensor partial_out_buf;
    torch::Tensor partial_m_buf;
    torch::Tensor partial_l_buf;
    float* stage1_out_ptr = out.data_ptr<float>();
    float* pm_ptr = nullptr;
    float* pl_ptr = nullptr;

    if (num_splits > 1) {
        const int64_t need_out = batch_sz * n_q_heads * num_splits * dim;
        const int64_t need_ml = batch_sz * n_q_heads * num_splits;
        if (partial_out_opt.has_value() && partial_out_opt.value().defined() &&
            partial_m_opt.has_value() && partial_m_opt.value().defined() &&
            partial_l_opt.has_value() && partial_l_opt.value().defined() &&
            partial_out_opt.value().numel() >= need_out &&
            partial_m_opt.value().numel() >= need_ml &&
            partial_l_opt.value().numel() >= need_ml &&
            partial_out_opt.value().is_contiguous() &&
            partial_m_opt.value().is_contiguous() &&
            partial_l_opt.value().is_contiguous() &&
            partial_out_opt.value().scalar_type() == torch::kFloat32 &&
            partial_m_opt.value().scalar_type() == torch::kFloat32 &&
            partial_l_opt.value().scalar_type() == torch::kFloat32) {
            partial_out_buf = partial_out_opt.value();
            partial_m_buf = partial_m_opt.value();
            partial_l_buf = partial_l_opt.value();
        } else {
            partial_out_buf = torch::empty({batch_sz, n_q_heads, num_splits, dim}, q_c.options());
            partial_m_buf = torch::empty({batch_sz, n_q_heads, num_splits}, q_c.options());
            partial_l_buf = torch::empty({batch_sz, n_q_heads, num_splits}, q_c.options());
        }
        stage1_out_ptr = partial_out_buf.data_ptr<float>();
        pm_ptr = partial_m_buf.data_ptr<float>();
        pl_ptr = partial_l_buf.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid1(
        static_cast<unsigned int>(n_kv_heads * n_g_tiles),
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(batch_sz));
    const float scale_log2 = static_cast<float>(attn_scale) * E8_V3_LOG2E;

    if (q_k == 8 && bpb_k == 27 && q_v == 8 && bpb_v == 27) {
        dispatch_e8_v3_gtile<8, 27, 8, 27>(
            g_tile, grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_log2);
    } else if (q_k == 4 && bpb_k == 19 && q_v == 4 && bpb_v == 19) {
        dispatch_e8_v3_gtile<4, 19, 4, 19>(
            g_tile, grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_log2);
    } else if (q_k == 4 && bpb_k == 16 && q_v == 4 && bpb_v == 16) {
        dispatch_e8_v3_gtile<4, 16, 4, 16>(
            g_tile, grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_log2);
    } else if (q_k == 6 && bpb_k == 24 && q_v == 6 && bpb_v == 24) {
        dispatch_e8_v3_gtile<6, 24, 6, 24>(
            g_tile, grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_log2);
    } else if (q_k == 6 && bpb_k == 24 && q_v == 4 && bpb_v == 16) {
        dispatch_e8_v3_gtile<6, 24, 4, 16>(
            g_tile, grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_log2);
    } else if (q_k == 12 && bpb_k == 32 && q_v == 12 && bpb_v == 32) {
        dispatch_e8_v3_gtile<12, 32, 12, 32>(
            g_tile, grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio, n_g_tiles,
            static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_log2);
    } else {
        TORCH_CHECK(false, "unsupported E8 rate pair for e8_decode_attn_v3");
    }

    if (num_splits > 1) {
        const dim3 grid2(
            static_cast<unsigned int>(n_q_heads),
            static_cast<unsigned int>(batch_sz));
        const int merge_threads = (dim <= 64) ? 64 : ((dim <= 128) ? 128 : 256);
        e8_decode_attn_v3_merge_kernel<<<grid2, merge_threads, 0, stream>>>(
            stage1_out_ptr,
            pm_ptr,
            pl_ptr,
            qv_f4,
            out.data_ptr<float>(),
            static_cast<int>(n_q_heads),
            gqa_ratio,
            num_splits,
            static_cast<int>(dim));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

}  // namespace loom_e8_v3
