#pragma once

// Speed-of-Light v2 CUDA KV-cache kernels for mate:
//   1. mate_cuda_e8_build_q4_lut     - Precomputed 512 KB L2-resident int8[65536, 8] LUT (2*v_hat) for q=4
//   2. mate_cuda_e8_decode_attn_v2   - Template-specialized E8 decode & M_Q=1..8 causal verify attention
//                                      (integer coset residual with zero __fdiv_rn, q=4 L2 LUT, dynamic
//                                      num_splits + persistent scratch, warp-shuffle merge, optional
//                                      inline FWHT+SO(4) rotation)
//   3. mate_cuda_qk_norm_rope_e8_pack - Single-launch fused QK-RMSNorm + RoPE + FWHT+SO(4) + E8 K/V pack
//   4. mate_cuda_kvarn_decode_attn   - Split-KV GQA KVarN (K4/V2, K4/V4, K2/V2) + FP16 sink/tail decode
//                                      & M_Q=1..8 causal verify attention with algebraic scale absorption
//
// Designed to be #included inside `namespace mate_cuda` in mate/csrc/mate_cuda_kernels.cu
// right after the existing E8 device helpers (decode_e8_block_device).

// ---------------------------------------------------------------------------
// Self-contained v2 device helpers (prefixed kv2_ to avoid redefinition
// regardless of include position within mate_cuda_kernels.cu).
// ---------------------------------------------------------------------------

__device__ __forceinline__ int kv2_mod_q_device(float cf, int q_mod) {
    const int ci = static_cast<int>(rintf(cf));
    const int r = ci % q_mod;
    return (r < 0) ? (r + q_mod) : r;
}

template <bool INVERSE>
__device__ __forceinline__ void kv2_apply_so4_4(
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
__device__ __forceinline__ void kv2_fwht_warp_4(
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

__device__ __forceinline__ void kv2_fwht_warp_8(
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

// Warp-level in-place FWHT + optional SO(4) rotation on a shared-memory vector of length
// dim in {64, 128, 256}. All 32 lanes of the warp must execute together.
template <bool INVERSE, bool APPLY_SO4>
__device__ __forceinline__ void kv2_warp_rotate_smem(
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
            if constexpr (APPLY_SO4) {
                ql = quats_head_f4[lane * 2 + 0];
                qr = quats_head_f4[lane * 2 + 1];
            }
        }
        constexpr float INV_SQRT_64 = 0.125f;
        if constexpr (!INVERSE) {
            kv2_fwht_warp_4<8>(v0, v1, v2, v3, lane, INV_SQRT_64);
            if constexpr (APPLY_SO4) {
                kv2_apply_so4_4<false>(v0, v1, v2, v3, ql, qr);
            }
        } else {
            if constexpr (APPLY_SO4) {
                kv2_apply_so4_4<true>(v0, v1, v2, v3, ql, qr);
            }
            kv2_fwht_warp_4<8>(v0, v1, v2, v3, lane, INV_SQRT_64);
        }
        if (active) {
            reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
        }
    } else if (dim == 128) {
        const float4 r = reinterpret_cast<const float4*>(vec_smem)[lane];
        float v0 = r.x, v1 = r.y, v2 = r.z, v3 = r.w;
        float4 ql = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (APPLY_SO4) {
            ql = quats_head_f4[lane * 2 + 0];
            qr = quats_head_f4[lane * 2 + 1];
        }
        constexpr float INV_SQRT_128 = 0.08838834764831845f;
        if constexpr (!INVERSE) {
            kv2_fwht_warp_4<16>(v0, v1, v2, v3, lane, INV_SQRT_128);
            if constexpr (APPLY_SO4) {
                kv2_apply_so4_4<false>(v0, v1, v2, v3, ql, qr);
            }
        } else {
            if constexpr (APPLY_SO4) {
                kv2_apply_so4_4<true>(v0, v1, v2, v3, ql, qr);
            }
            kv2_fwht_warp_4<16>(v0, v1, v2, v3, lane, INV_SQRT_128);
        }
        reinterpret_cast<float4*>(vec_smem)[lane] = make_float4(v0, v1, v2, v3);
    } else if (dim == 256) {
        float4* f4 = reinterpret_cast<float4*>(vec_smem);
        const float4 r0 = f4[lane * 2 + 0];
        const float4 r1 = f4[lane * 2 + 1];
        float v0 = r0.x, v1 = r0.y, v2 = r0.z, v3 = r0.w;
        float v4 = r1.x, v5 = r1.y, v6 = r1.z, v7 = r1.w;
        float4 ql0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qr0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 ql1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qr1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (APPLY_SO4) {
            ql0 = quats_head_f4[lane * 4 + 0];
            qr0 = quats_head_f4[lane * 4 + 1];
            ql1 = quats_head_f4[lane * 4 + 2];
            qr1 = quats_head_f4[lane * 4 + 3];
        }
        if constexpr (!INVERSE) {
            kv2_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            if constexpr (APPLY_SO4) {
                kv2_apply_so4_4<false>(v0, v1, v2, v3, ql0, qr0);
                kv2_apply_so4_4<false>(v4, v5, v6, v7, ql1, qr1);
            }
        } else {
            if constexpr (APPLY_SO4) {
                kv2_apply_so4_4<true>(v0, v1, v2, v3, ql0, qr0);
                kv2_apply_so4_4<true>(v4, v5, v6, v7, ql1, qr1);
            }
            kv2_fwht_warp_8(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        }
        f4[lane * 2 + 0] = make_float4(v0, v1, v2, v3);
        f4[lane * 2 + 1] = make_float4(v4, v5, v6, v7);
    }
}

// ---------------------------------------------------------------------------
// Exact Integer-Preserving E8 Coset Residual (Zero __fdiv_rn!)
//   Because every coordinate w[i] = (d @ G)[i] is an exact half-integer and q
//   is even (4, 6, 8, 12), 2*w[i] and 2*(w[i] - q/2) are exact integers.
//   Unsigned division by compile-time M = 2*Q_MOD compiles to IMUL.HI + shift
//   and reproduces round-half-to-even + lowest-index argmax tie-break bit-for-bit.
// ---------------------------------------------------------------------------

template <int Q_MOD>
__device__ __forceinline__ void kv2_d8_coset_residual_int2(
    const int u2[8], int r2[8]) {
    constexpr int M = 2 * Q_MOD;
    constexpr int BIAS = 4 * M;
    int z[8];
    int sum_i = 0;
    int best_ad = -1;
    int best_i = 0;
    int best_diff = 0;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t pos = static_cast<uint32_t>(u2[i] + BIAS);
        const uint32_t q_u = pos / static_cast<uint32_t>(M);
        const int rem = static_cast<int>(pos - q_u * static_cast<uint32_t>(M));
        int zi = static_cast<int>(q_u) - 4;
        // Round-half-to-even for u2 / M: exact half occurs at rem == Q_MOD.
        if (rem > Q_MOD || (rem == Q_MOD && (zi & 1) != 0)) {
            zi += 1;
        }
        z[i] = zi;
        sum_i += zi;
        const int diff = u2[i] - M * zi;
        const int ad = (diff < 0) ? -diff : diff;
        if (ad > best_ad) {
            best_ad = ad;
            best_i = i;
            best_diff = diff;
        }
    }

    if ((sum_i & 1) != 0) {
        const int step = (best_diff >= 0) ? 1 : -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i == best_i) {
                z[i] += step;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r2[i] = u2[i] - M * z[i];
    }
}

template <int Q_MOD>
__device__ __forceinline__ void kv2_e8_coset_residual_int2(
    const int w2[8], int out2[8]) {
    int r0[8];
    int w2_shift[8];
    int r1[8];

    kv2_d8_coset_residual_int2<Q_MOD>(w2, r0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w2_shift[i] = w2[i] - Q_MOD;
    }
    kv2_d8_coset_residual_int2<Q_MOD>(w2_shift, r1);

    int d0 = 0;
    int d1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0 += r0[i] * r0[i];
        d1 += r1[i] * r1[i];
    }

    const bool use_r0 = (d0 <= d1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = use_r0 ? r0[i] : r1[i];
    }
}

template <int BPB>
__device__ __forceinline__ void kv2_unpack_e8_block_t(
    const uint8_t* __restrict__ row,
    int blk,
    int n_blocks,
    int runtime_bpb,
    uint32_t& code_out,
    int& beta_idx_out) {
    if constexpr (BPB == 24) {
        const uint32_t word = load_u24_le(row, blk * 3);
        code_out = word & 0x1FFFFFu;
        beta_idx_out = static_cast<int>((word >> 21) & 0x7u);
    } else if constexpr (BPB == 32) {
        const uint32_t word = load_u32_le(row, blk * 4);
        code_out = word & 0x1FFFFFFFu;
        beta_idx_out = static_cast<int>((word >> 29) & 0x7u);
    } else if constexpr (BPB == 27) {
        code_out = load_u24_le(row, blk * 3);
        const int grp = blk >> 3;
        const int lane = blk & 7;
        const uint32_t b24 = load_u24_le(row, n_blocks * 3 + grp * 3);
        beta_idx_out = static_cast<int>((b24 >> (lane * 3)) & 0x7u);
    } else if constexpr (BPB == 19) {
        code_out = load_u16_le(row, blk * 2);
        const int grp = blk >> 3;
        const int lane = blk & 7;
        const uint32_t b24 = load_u24_le(row, n_blocks * 2 + grp * 3);
        beta_idx_out = static_cast<int>((b24 >> (lane * 3)) & 0x7u);
    } else if constexpr (BPB == 16) {
        code_out = load_u16_le(row, blk * 2);
        beta_idx_out = 0;
    } else {
        unpack_e8_block_device(row, blk, n_blocks, runtime_bpb, code_out, beta_idx_out);
    }
}

template <int Q_MOD>
__device__ __forceinline__ void kv2_decode_e8_block_t(
    uint32_t code,
    float scale,
    int runtime_q,
    const int2* __restrict__ q4_lut,
    float out[8]) {
    if constexpr (Q_MOD == 4) {
        if (q4_lut != nullptr) {
            const int2 raw = q4_lut[code & 0xFFFFu];
            const int8_t* v2 = reinterpret_cast<const int8_t*>(&raw);
            const float half_scale = 0.5f * scale;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[i] = static_cast<float>(v2[i]) * half_scale;
            }
            return;
        }
        const int d0 = static_cast<int>(code & 3u);
        const int d1 = static_cast<int>((code >> 2) & 3u);
        const int d2 = static_cast<int>((code >> 4) & 3u);
        const int d3 = static_cast<int>((code >> 6) & 3u);
        const int d4 = static_cast<int>((code >> 8) & 3u);
        const int d5 = static_cast<int>((code >> 10) & 3u);
        const int d6 = static_cast<int>((code >> 12) & 3u);
        const int d7 = static_cast<int>((code >> 14) & 3u);
        int w2[8] = {
            4 * d0 - 2 * d1 + d7,
            2 * (d1 - d2) + d7,
            2 * (d2 - d3) + d7,
            2 * (d3 - d4) + d7,
            2 * (d4 - d5) + d7,
            2 * (d5 - d6) + d7,
            2 * d6 + d7,
            d7
        };
        int v2[8];
        kv2_e8_coset_residual_int2<4>(w2, v2);
        const float half_scale = 0.5f * scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<float>(v2[i]) * half_scale;
        }
    } else if constexpr (Q_MOD == 6) {
        const uint32_t hi4 = code / 1296u;
        const uint32_t lo4 = code - hi4 * 1296u;
        const uint32_t p1 = lo4 / 36u;
        const uint32_t p0 = lo4 - p1 * 36u;
        const uint32_t p3 = hi4 / 36u;
        const uint32_t p2 = hi4 - p3 * 36u;
        const int d1 = static_cast<int>(p0 / 6u), d0 = static_cast<int>(p0 - d1 * 6u);
        const int d3 = static_cast<int>(p1 / 6u), d2 = static_cast<int>(p1 - d3 * 6u);
        const int d5 = static_cast<int>(p2 / 6u), d4 = static_cast<int>(p2 - d5 * 6u);
        const int d7 = static_cast<int>(p3 / 6u), d6 = static_cast<int>(p3 - d7 * 6u);
        int w2[8] = {
            4 * d0 - 2 * d1 + d7,
            2 * (d1 - d2) + d7,
            2 * (d2 - d3) + d7,
            2 * (d3 - d4) + d7,
            2 * (d4 - d5) + d7,
            2 * (d5 - d6) + d7,
            2 * d6 + d7,
            d7
        };
        int v2[8];
        kv2_e8_coset_residual_int2<6>(w2, v2);
        const float half_scale = 0.5f * scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<float>(v2[i]) * half_scale;
        }
    } else if constexpr (Q_MOD == 8) {
        const int d0 = static_cast<int>(code & 7u);
        const int d1 = static_cast<int>((code >> 3) & 7u);
        const int d2 = static_cast<int>((code >> 6) & 7u);
        const int d3 = static_cast<int>((code >> 9) & 7u);
        const int d4 = static_cast<int>((code >> 12) & 7u);
        const int d5 = static_cast<int>((code >> 15) & 7u);
        const int d6 = static_cast<int>((code >> 18) & 7u);
        const int d7 = static_cast<int>((code >> 21) & 7u);
        int w2[8] = {
            4 * d0 - 2 * d1 + d7,
            2 * (d1 - d2) + d7,
            2 * (d2 - d3) + d7,
            2 * (d3 - d4) + d7,
            2 * (d4 - d5) + d7,
            2 * (d5 - d6) + d7,
            2 * d6 + d7,
            d7
        };
        int v2[8];
        kv2_e8_coset_residual_int2<8>(w2, v2);
        const float half_scale = 0.5f * scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<float>(v2[i]) * half_scale;
        }
    } else if constexpr (Q_MOD == 12) {
        const uint32_t hi4 = code / 20736u;
        const uint32_t lo4 = code - hi4 * 20736u;
        const uint32_t p1 = lo4 / 144u;
        const uint32_t p0 = lo4 - p1 * 144u;
        const uint32_t p3 = hi4 / 144u;
        const uint32_t p2 = hi4 - p3 * 144u;
        const int d1 = static_cast<int>(p0 / 12u), d0 = static_cast<int>(p0 - d1 * 12u);
        const int d3 = static_cast<int>(p1 / 12u), d2 = static_cast<int>(p1 - d3 * 12u);
        const int d5 = static_cast<int>(p2 / 12u), d4 = static_cast<int>(p2 - d5 * 12u);
        const int d7 = static_cast<int>(p3 / 12u), d6 = static_cast<int>(p3 - d7 * 12u);
        int w2[8] = {
            4 * d0 - 2 * d1 + d7,
            2 * (d1 - d2) + d7,
            2 * (d2 - d3) + d7,
            2 * (d3 - d4) + d7,
            2 * (d4 - d5) + d7,
            2 * (d5 - d6) + d7,
            2 * d6 + d7,
            d7
        };
        int v2[8];
        kv2_e8_coset_residual_int2<12>(w2, v2);
        const float half_scale = 0.5f * scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<float>(v2[i]) * half_scale;
        }
    } else {
        if (runtime_q == 4 && q4_lut != nullptr) {
            const int2 raw = q4_lut[code & 0xFFFFu];
            const int8_t* v2 = reinterpret_cast<const int8_t*>(&raw);
            const float half_scale = 0.5f * scale;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[i] = static_cast<float>(v2[i]) * half_scale;
            }
        } else if (runtime_q == 6) {
            kv2_decode_e8_block_t<6>(code, scale, 6, nullptr, out);
        } else if (runtime_q == 8) {
            kv2_decode_e8_block_t<8>(code, scale, 8, nullptr, out);
        } else if (runtime_q == 12) {
            kv2_decode_e8_block_t<12>(code, scale, 12, nullptr, out);
        } else if (runtime_q == 4) {
            kv2_decode_e8_block_t<4>(code, scale, 4, nullptr, out);
        } else {
            decode_e8_block_device(code, scale, runtime_q, out);
        }
    }
}

// ===========================================================================
// Piece 1A: mate_cuda_e8_build_q4_lut
//   Builds 512 KB L2-resident int8[65536, 8] table holding exact 2*v_hat for
//   every 16-bit q=4 E8 coset index.
// ===========================================================================

__global__ void e8_build_q4_lut_kernel(int2* __restrict__ lut_out) {
    const uint32_t code = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (code >= 65536u) {
        return;
    }
    const int d0 = static_cast<int>(code & 3u);
    const int d1 = static_cast<int>((code >> 2) & 3u);
    const int d2 = static_cast<int>((code >> 4) & 3u);
    const int d3 = static_cast<int>((code >> 6) & 3u);
    const int d4 = static_cast<int>((code >> 8) & 3u);
    const int d5 = static_cast<int>((code >> 10) & 3u);
    const int d6 = static_cast<int>((code >> 12) & 3u);
    const int d7 = static_cast<int>((code >> 14) & 3u);
    int w2[8] = {
        4 * d0 - 2 * d1 + d7,
        2 * (d1 - d2) + d7,
        2 * (d2 - d3) + d7,
        2 * (d3 - d4) + d7,
        2 * (d4 - d5) + d7,
        2 * (d5 - d6) + d7,
        2 * d6 + d7,
        d7
    };
    int v2[8];
    kv2_e8_coset_residual_int2<4>(w2, v2);

    int8_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed[i] = static_cast<int8_t>(v2[i]);
    }
    lut_out[code] = *reinterpret_cast<const int2*>(packed);
}

torch::Tensor mate_cuda_e8_build_q4_lut(int64_t device_index = -1) {
    const c10::DeviceIndex dev_idx = (device_index >= 0)
        ? static_cast<c10::DeviceIndex>(device_index)
        : c10::cuda::current_device();
    c10::cuda::CUDAGuard device_guard(dev_idx);
    auto opts = torch::TensorOptions()
                    .dtype(torch::kInt8)
                    .device(torch::kCUDA, dev_idx);
    auto lut = torch::empty({65536, 8}, opts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    e8_build_q4_lut_kernel<<<256, 256, 0, stream>>>(
        reinterpret_cast<int2*>(lut.data_ptr<int8_t>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return lut;
}

// ===========================================================================
// Piece 1B: mate_cuda_e8_decode_attn_v2
//   Template-specialized E8 decode & multi-query causal verify attention:
//     - Zero __fdiv_rn (exact integer coset residual + 512 KB q=4 L2 LUT)
//     - Dynamic num_splits (1 when seq_len_hint <= 2048 or max_splits == 1)
//     - Optional caller-provided persistent scratch buffers (CUDA Graph safe)
//     - Warp-shuffle block & split merge (zero tid==0 serial loops)
//     - Multi-query M_Q in {1, 2, 4, 8} unpacking each K/V block ONCE with
//       inline causal mask `t <= start_pos + qm`
//     - Optional inline quats_k / quats_v FWHT+SO(4) rotation
// ===========================================================================

static constexpr int KV2_E8_THREADS = 128;

template <int Q_K, int BPB_K, int Q_V, int BPB_V, int M_Q>
__global__ void __launch_bounds__(128, 4) e8_decode_attn_v2_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const void* __restrict__ k_rms,
    const uint8_t* __restrict__ v_packed,
    const void* __restrict__ v_rms,
    const float* __restrict__ betas_k,
    const float* __restrict__ betas_v,
    const int2* __restrict__ q4_lut,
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
    int m_q_runtime,
    int max_seq_len,
    int dim,
    int bpv_k,
    int bpv_v,
    int runtime_qk,
    int runtime_bpbk,
    int runtime_qv,
    int runtime_bpbv,
    int k_rms_dtype,
    int v_rms_dtype,
    int seq_len_is_i64,
    int pos_is_provided,
    int pos_is_i64,
    int num_splits,
    float attn_scale) {
    constexpr int G_TILE = (M_Q == 1) ? 4 : ((M_Q == 2) ? 2 : 1);
    constexpr int P_CAP = G_TILE * M_Q;

    const int kvh = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int lanes_per_tok = (dim <= 64) ? 8 : ((dim <= 128) ? 16 : 32);
    const int n_toks = KV2_E8_THREADS / lanes_per_tok;
    const int grp = tid / lanes_per_tok;
    const int lane_t = tid & (lanes_per_tok - 1);
    const int n_blocks = dim >> 3;
    const bool valid_blk = (lane_t < n_blocks);

    const int64_t raw_seq = seq_len_is_i64
        ? reinterpret_cast<const int64_t*>(seq_len_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[0]);
    const int seq_len = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));

    const int start_pos = pos_is_provided
        ? static_cast<int>(pos_is_i64
            ? reinterpret_cast<const int64_t*>(pos_ptr)[0]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0]))
        : (seq_len - m_q_runtime);

    // Clamp active tokens to the causal horizon of the latest query token.
    const int causal_limit = start_pos + m_q_runtime;
    const int eff_seq = (seq_len < causal_limit) ? seq_len : ((causal_limit > 0) ? causal_limit : 0);

    const int t_start = static_cast<int>(
        (static_cast<int64_t>(eff_seq) * split_id) / num_splits);
    const int t_end = static_cast<int>(
        (static_cast<int64_t>(eff_seq) * (split_id + 1)) / num_splits);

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
    __shared__ float sh_q[P_CAP * 256];
    __shared__ float sh_acc[KV2_E8_THREADS * 8];
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];
    __shared__ float sh_w[16];

    if (tid < 8) {
        sh_betas_k[tid] = betas_k[tid];
        sh_betas_v[tid] = betas_v[tid];
    }

    for (int g_base = 0; g_base < gqa_ratio; g_base += G_TILE) {
        int g_cnt = gqa_ratio - g_base;
        if (g_cnt > G_TILE) g_cnt = G_TILE;
        const int p_cnt = g_cnt * m_q_runtime;

        // Empty split fast exit
        if (t_start >= t_end) {
            for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
                const int64_t qh_global =
                    static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
                for (int qm = 0; qm < m_q_runtime; ++qm) {
                    const int64_t q_slot = qh_global * m_q_runtime + qm;
                    if (num_splits == 1) {
                        float* dst = out_or_partial + q_slot * dim;
                        for (int d = tid; d < dim; d += KV2_E8_THREADS) {
                            dst[d] = 0.0f;
                        }
                    } else {
                        const int64_t slot = q_slot * num_splits + split_id;
                        if (tid == 0) {
                            partial_m[slot] = -1e30f;
                            partial_l[slot] = 0.0f;
                        }
                        float* dst = out_or_partial + slot * dim;
                        for (int d = tid; d < dim; d += KV2_E8_THREADS) {
                            dst[d] = 0.0f;
                        }
                    }
                }
            }
            continue;
        }

        // Load P_CAP query vectors [g_cnt, m_q_runtime, dim] into sh_q
        for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
            const int64_t qh_global =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
            for (int qm = 0; qm < m_q_runtime; ++qm) {
                const int p_idx = g_loc * M_Q + qm;
                const int64_t src_off = (qh_global * m_q_runtime + qm) * dim;
                float* dst_sh = sh_q + p_idx * dim;
                for (int d = tid; d < dim; d += KV2_E8_THREADS) {
                    dst_sh[d] = q_in[src_off + d];
                }
            }
        }
        __syncthreads();

        // Optional inline forward FWHT + SO(4) rotation of queries (1 launch total)
        if (qk_head != nullptr) {
            for (int idx = warp_id; idx < p_cnt; idx += 4) {
                const int g_loc = idx / m_q_runtime;
                const int qm = idx - g_loc * m_q_runtime;
                const int p_idx = g_loc * M_Q + qm;
                kv2_warp_rotate_smem<false, true>(sh_q + p_idx * dim, qk_head, dim, lane);
            }
            __syncthreads();
        }

        float acc[P_CAP][8];
        float m_p[P_CAP];
        float l_p[P_CAP];
        #pragma unroll
        for (int p = 0; p < P_CAP; ++p) {
            m_p[p] = -1e30f;
            l_p[p] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[p][i] = 0.0f;
            }
        }

        // Sequence loop: ZERO __syncthreads(), pure intra-warp __shfl_xor_sync.
        // Each K/V E8 block is unpacked and decoded ONCE across all G_TILE * M_Q queries.
        for (int t_base = t_start; t_base < t_end; t_base += n_toks) {
            const int t = t_base + grp;
            const bool active_t = (t < t_end);

            float k8[8];
            if (active_t && valid_blk) {
                uint32_t code_k = 0u;
                int bi_k = 0;
                kv2_unpack_e8_block_t<BPB_K>(
                    kp_head + static_cast<int64_t>(t) * bpv_k,
                    lane_t, n_blocks, runtime_bpbk, code_k, bi_k);
                kv2_decode_e8_block_t<Q_K>(code_k, sh_betas_k[bi_k], runtime_qk, q4_lut, k8);
            }

            const float k_mult = active_t
                ? (load_rms_typed(k_rms, rms_head_off + t, k_rms_dtype) * attn_scale)
                : 0.0f;

            float score[P_CAP];
            #pragma unroll
            for (int p = 0; p < P_CAP; ++p) {
                const int g_loc = p / M_Q;
                const int qm = p - g_loc * M_Q;
                const bool pair_ok = (g_loc < g_cnt) && (qm < m_q_runtime);
                float dot = 0.0f;
                if (pair_ok && active_t && valid_blk) {
                    const float* q_blk = sh_q + p * dim + lane_t * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dot = fmaf(q_blk[i], k8[i], dot);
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
                score[p] = (t <= start_pos + qm) ? (dot * k_mult) : -1e30f;
            }

            if (active_t) {
                bool need_v = false;
                #pragma unroll
                for (int p = 0; p < P_CAP; ++p) {
                    const int g_loc = p / M_Q;
                    const int qm = p - g_loc * M_Q;
                    if (g_loc < g_cnt && qm < m_q_runtime && t <= start_pos + qm) {
                        if (l_p[p] == 0.0f || (score[p] - m_p[p]) >= -11.5f) {
                            need_v = true;
                        }
                    }
                }

                // Softmax-Tail V-Skip: skip V HBM read + E8 decode when all valid pairs have exp(delta) < 1e-5.
                if (need_v) {
                    float v8[8];
                    const float v_r = load_rms_typed(v_rms, rms_head_off + t, v_rms_dtype);
                    if (valid_blk) {
                        uint32_t code_v = 0u;
                        int bi_v = 0;
                        kv2_unpack_e8_block_t<BPB_V>(
                            vp_head + static_cast<int64_t>(t) * bpv_v,
                            lane_t, n_blocks, runtime_bpbv, code_v, bi_v);
                        kv2_decode_e8_block_t<Q_V>(
                            code_v, sh_betas_v[bi_v] * v_r, runtime_qv, q4_lut, v8);
                    }

                    #pragma unroll
                    for (int p = 0; p < P_CAP; ++p) {
                        const int g_loc = p / M_Q;
                        const int qm = p - g_loc * M_Q;
                        if (g_loc < g_cnt && qm < m_q_runtime && t <= start_pos + qm) {
                            float alpha = 1.0f;
                            float w_exp = 1.0f;
                            if (l_p[p] == 0.0f) {
                                m_p[p] = score[p];
                                l_p[p] = 1.0f;
                                alpha = 0.0f;
                            } else if (score[p] > m_p[p]) {
                                alpha = expf(m_p[p] - score[p]);
                                m_p[p] = score[p];
                                l_p[p] = l_p[p] * alpha + 1.0f;
                            } else {
                                w_exp = expf(score[p] - m_p[p]);
                                l_p[p] += w_exp;
                            }
                            if (valid_blk) {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[p][i] = fmaf(acc[p][i], alpha, w_exp * v8[i]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Merge n_toks token-groups per active (g_loc, qm) using Warp-0 shuffle reduction
        for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
            const int64_t qh_global =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
            for (int qm = 0; qm < m_q_runtime; ++qm) {
                const int p_idx = g_loc * M_Q + qm;
                const int64_t q_slot = qh_global * m_q_runtime + qm;

                if (lane_t == 0) {
                    sh_m[grp] = m_p[p_idx];
                    sh_l[grp] = l_p[p_idx];
                }
                if (valid_blk) {
                    float* dst_sh = sh_acc + grp * dim + lane_t * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst_sh[i] = acc[p_idx][i];
                    }
                }
                __syncthreads();

                // Warp-0 parallel reduction across n_toks <= 16 groups (zero serial loop)
                if (tid < 32) {
                    const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
                    const float my_m = has_g ? sh_m[tid] : -1e30f;
                    const float my_l = has_g ? sh_l[tid] : 0.0f;

                    float m_blk = my_m;
                    #pragma unroll
                    for (int delta = 8; delta > 0; delta >>= 1) {
                        m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, delta));
                    }

                    const float my_w = has_g ? expf(my_m - m_blk) : 0.0f;
                    float l_blk = my_l * my_w;
                    #pragma unroll
                    for (int delta = 8; delta > 0; delta >>= 1) {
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
                    // Combine into sh_q[0..dim-1], apply inline inverse SO(4)+FWHT in Warp 0, then store
                    for (int d = tid; d < dim; d += KV2_E8_THREADS) {
                        float out_val = 0.0f;
                        for (int gg = 0; gg < n_toks; ++gg) {
                            out_val = fmaf(sh_acc[gg * dim + d], sh_w[gg], out_val);
                        }
                        sh_q[d] = out_val;
                    }
                    __syncthreads();
                    if (tid < 32) {
                        kv2_warp_rotate_smem<true, true>(sh_q, qv_head, dim, lane);
                    }
                    __syncthreads();
                    for (int d = tid; d < dim; d += KV2_E8_THREADS) {
                        dst_out[d] = sh_q[d];
                    }
                    __syncthreads();
                } else {
                    for (int d = tid; d < dim; d += KV2_E8_THREADS) {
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
    }
}

__global__ void e8_decode_attn_v2_merge_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float4* __restrict__ quats_v_f4,
    float* __restrict__ out_final,
    int n_q_heads,
    int gqa_ratio,
    int m_q,
    int num_splits,
    int dim) {
    const int q_slot_in_b = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int qh = q_slot_in_b / m_q;
    const int kvh = qh / gqa_ratio;
    const int64_t q_slot = static_cast<int64_t>(b) * (n_q_heads * m_q) + q_slot_in_b;
    const float* m_ptr = partial_m + q_slot * num_splits;
    const float* l_ptr = partial_l + q_slot * num_splits;

    __shared__ float sh_w[32];
    __shared__ float sh_out[256];

    // Warp-0 parallel split reduction (num_splits <= 32)
    if (tid < 32) {
        const bool has_s = (tid < num_splits) && (l_ptr[tid] > 0.0f);
        const float my_m = has_s ? m_ptr[tid] : -1e30f;
        const float my_l = has_s ? l_ptr[tid] : 0.0f;

        float m_tot = my_m;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            m_tot = fmaxf(m_tot, __shfl_xor_sync(0xFFFFFFFFu, m_tot, delta));
        }

        const float my_w = has_s ? expf(my_m - m_tot) : 0.0f;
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
            kv2_warp_rotate_smem<true, true>(sh_out, qv_head, dim, tid);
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
static void dispatch_e8_v2_mq(
    dim3 grid1,
    cudaStream_t stream,
    const float* q_in,
    const uint8_t* k_packed,
    const void* k_rms,
    const uint8_t* v_packed,
    const void* v_rms,
    const float* betas_k,
    const float* betas_v,
    const int2* q4_lut,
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
    int m_q,
    int max_seq_len,
    int dim,
    int bpv_k,
    int bpv_v,
    int runtime_qk,
    int runtime_bpbk,
    int runtime_qv,
    int runtime_bpbv,
    int k_rms_dtype,
    int v_rms_dtype,
    int seq_is_i64,
    int pos_provided,
    int pos_is_i64,
    int num_splits,
    float scale_f) {
    if (m_q == 1) {
        e8_decode_attn_v2_kernel<Q_K, BPB_K, Q_V, BPB_V, 1>
            <<<grid1, KV2_E8_THREADS, 0, stream>>>(
                q_in, k_packed, k_rms, v_packed, v_rms, betas_k, betas_v, q4_lut,
                quats_k_f4, quats_v_f4, seq_len_ptr, pos_ptr, stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_q, max_seq_len, dim, bpv_k, bpv_v,
                runtime_qk, runtime_bpbk, runtime_qv, runtime_bpbv,
                k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64,
                num_splits, scale_f);
    } else if (m_q <= 2) {
        e8_decode_attn_v2_kernel<Q_K, BPB_K, Q_V, BPB_V, 2>
            <<<grid1, KV2_E8_THREADS, 0, stream>>>(
                q_in, k_packed, k_rms, v_packed, v_rms, betas_k, betas_v, q4_lut,
                quats_k_f4, quats_v_f4, seq_len_ptr, pos_ptr, stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_q, max_seq_len, dim, bpv_k, bpv_v,
                runtime_qk, runtime_bpbk, runtime_qv, runtime_bpbv,
                k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64,
                num_splits, scale_f);
    } else if (m_q <= 4) {
        e8_decode_attn_v2_kernel<Q_K, BPB_K, Q_V, BPB_V, 4>
            <<<grid1, KV2_E8_THREADS, 0, stream>>>(
                q_in, k_packed, k_rms, v_packed, v_rms, betas_k, betas_v, q4_lut,
                quats_k_f4, quats_v_f4, seq_len_ptr, pos_ptr, stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_q, max_seq_len, dim, bpv_k, bpv_v,
                runtime_qk, runtime_bpbk, runtime_qv, runtime_bpbv,
                k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64,
                num_splits, scale_f);
    } else {
        e8_decode_attn_v2_kernel<Q_K, BPB_K, Q_V, BPB_V, 8>
            <<<grid1, KV2_E8_THREADS, 0, stream>>>(
                q_in, k_packed, k_rms, v_packed, v_rms, betas_k, betas_v, q4_lut,
                quats_k_f4, quats_v_f4, seq_len_ptr, pos_ptr, stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_q, max_seq_len, dim, bpv_k, bpv_v,
                runtime_qk, runtime_bpbk, runtime_qv, runtime_bpbv,
                k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64,
                num_splits, scale_f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_e8_decode_attn_v2(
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
    c10::optional<torch::Tensor> pos_tensor = c10::nullopt,
    c10::optional<torch::Tensor> q4_lut = c10::nullopt,
    c10::optional<torch::Tensor> quats_k = c10::nullopt,
    c10::optional<torch::Tensor> quats_v = c10::nullopt,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    int64_t seq_len_hint = -1,
    int64_t max_splits = 32) {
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
                "q_in must have shape [B, H_q, D] or [B, H_q, M_Q, D]");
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

    TORCH_CHECK(m_q >= 1 && m_q <= 8, "M_Q must be in [1, 8]");
    TORCH_CHECK(dim > 0 && dim <= 256 && (dim % 8) == 0,
                "D must be a multiple of 8 in [8, 256]");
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

    const int2* lut_ptr = nullptr;
    torch::Tensor lut_c;
    if (q4_lut.has_value() && q4_lut.value().defined() && q4_lut.value().numel() > 0) {
        lut_c = q4_lut.value().contiguous();
        TORCH_CHECK(lut_c.is_cuda() && lut_c.scalar_type() == torch::kInt8 &&
                    lut_c.numel() == 65536 * 8,
                    "q4_lut must be CUDA int8[65536, 8]");
        lut_ptr = reinterpret_cast<const int2*>(lut_c.data_ptr<int8_t>());
    }

    const float4* qk_f4 = nullptr;
    torch::Tensor qk_c;
    if (quats_k.has_value() && quats_k.value().defined() && quats_k.value().numel() > 0) {
        TORCH_CHECK(dim == 64 || dim == 128 || dim == 256,
                    "inline quats_k rotation requires D in {64, 128, 256}");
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
        TORCH_CHECK(dim == 64 || dim == 128 || dim == 256,
                    "inline quats_v rotation requires D in {64, 128, 256}");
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
    const int k_rms_dtype = scalar_type_to_code(kr_c.scalar_type());
    const int v_rms_dtype = scalar_type_to_code(vr_c.scalar_type());
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    // Dynamic num_splits: single-launch path (num_splits=1) for short contexts or max_splits<=1.
    int num_splits = 1;
    const int cap_splits = (max_splits < 1) ? 1 : ((max_splits > 32) ? 32 : static_cast<int>(max_splits));
    if (cap_splits > 1 && !(seq_len_hint >= 0 && seq_len_hint <= 2048)) {
        const int64_t base_blocks = batch_sz * n_kv_heads;
        num_splits = static_cast<int>((128 + base_blocks - 1) / base_blocks);
        const int64_t eff_len = (seq_len_hint > 0) ? seq_len_hint : max_seq_len;
        const int max_useful = static_cast<int>(eff_len < 128 ? 1 : ((eff_len + 127) / 128));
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
        const int64_t need_out = batch_sz * n_q_heads * m_q * num_splits * dim;
        const int64_t need_ml = batch_sz * n_q_heads * m_q * num_splits;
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
            partial_out_buf = torch::empty({batch_sz, n_q_heads, m_q, num_splits, dim}, q_c.options());
            partial_m_buf = torch::empty({batch_sz, n_q_heads, m_q, num_splits}, q_c.options());
            partial_l_buf = torch::empty({batch_sz, n_q_heads, m_q, num_splits}, q_c.options());
        }
        stage1_out_ptr = partial_out_buf.data_ptr<float>();
        pm_ptr = partial_m_buf.data_ptr<float>();
        pl_ptr = partial_l_buf.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid1(
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(batch_sz));
    const float scale_f = static_cast<float>(attn_scale);

    // Template-specialized dispatch across the 6 primary E8 rate pairs + generic fallback
    if (q_k == 8 && bpb_k == 27 && q_v == 8 && bpb_v == 27) {
        dispatch_e8_v2_mq<8, 27, 8, 27>(
            grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            lut_ptr, qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            static_cast<int>(q_k), static_cast<int>(bpb_k), static_cast<int>(q_v), static_cast<int>(bpb_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else if (q_k == 6 && bpb_k == 24 && q_v == 6 && bpb_v == 24) {
        dispatch_e8_v2_mq<6, 24, 6, 24>(
            grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            lut_ptr, qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            static_cast<int>(q_k), static_cast<int>(bpb_k), static_cast<int>(q_v), static_cast<int>(bpb_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else if (q_k == 6 && bpb_k == 24 && q_v == 4 && bpb_v == 16) {
        dispatch_e8_v2_mq<6, 24, 4, 16>(
            grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            lut_ptr, qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            static_cast<int>(q_k), static_cast<int>(bpb_k), static_cast<int>(q_v), static_cast<int>(bpb_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else if (q_k == 4 && bpb_k == 19 && q_v == 4 && bpb_v == 19) {
        dispatch_e8_v2_mq<4, 19, 4, 19>(
            grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            lut_ptr, qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            static_cast<int>(q_k), static_cast<int>(bpb_k), static_cast<int>(q_v), static_cast<int>(bpb_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else if (q_k == 4 && bpb_k == 16 && q_v == 4 && bpb_v == 16) {
        dispatch_e8_v2_mq<4, 16, 4, 16>(
            grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            lut_ptr, qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            static_cast<int>(q_k), static_cast<int>(bpb_k), static_cast<int>(q_v), static_cast<int>(bpb_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else if (q_k == 12 && bpb_k == 32 && q_v == 12 && bpb_v == 32) {
        dispatch_e8_v2_mq<12, 32, 12, 32>(
            grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            lut_ptr, qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            static_cast<int>(q_k), static_cast<int>(bpb_k), static_cast<int>(q_v), static_cast<int>(bpb_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else {
        dispatch_e8_v2_mq<0, 0, 0, 0>(
            grid1, stream, q_c.data_ptr<float>(), kp_c.data_ptr<uint8_t>(), kr_c.data_ptr(),
            vp_c.data_ptr<uint8_t>(), vr_c.data_ptr(), bk_c.data_ptr<float>(), bv_c.data_ptr<float>(),
            lut_ptr, qk_f4, qv_f4, seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(max_seq_len), static_cast<int>(dim),
            static_cast<int>(bpv_k), static_cast<int>(bpv_v),
            static_cast<int>(q_k), static_cast<int>(bpb_k), static_cast<int>(q_v), static_cast<int>(bpb_v),
            k_rms_dtype, v_rms_dtype, seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    }

    if (num_splits > 1) {
        const dim3 grid2(
            static_cast<unsigned int>(n_q_heads * m_q),
            static_cast<unsigned int>(batch_sz));
        const int merge_threads = (dim <= 64) ? 64 : ((dim <= 128) ? 128 : 256);
        e8_decode_attn_v2_merge_kernel<<<grid2, merge_threads, 0, stream>>>(
            stage1_out_ptr,
            pm_ptr,
            pl_ptr,
            qv_f4,
            out.data_ptr<float>(),
            static_cast<int>(n_q_heads),
            gqa_ratio,
            static_cast<int>(m_q),
            num_splits,
            static_cast<int>(dim));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

// ===========================================================================
// Piece 1C: mate_cuda_qk_norm_rope_e8_pack
//   Single-launch fused QK-RMSNorm + RoPE + FWHT+SO(4) + E8 K/V bit-pack
//   for M=1..8 decode/verify. Replaces ~26 PyTorch ops/layer with 1 launch.
// ===========================================================================

__device__ __forceinline__ void kv2_e8_encode_pack_warp(
    const float* __restrict__ vec_smem,
    const float* __restrict__ betas,
    const int2* __restrict__ q4_lut,
    uint8_t* __restrict__ dst_row,
    void* __restrict__ dst_rms,
    int64_t rms_idx,
    int padded_dim,
    int q_mod,
    int bpb,
    int rms_dtype_code,
    int lane) {
    const int n_blocks = padded_dim >> 3;

    float x8[8];
    float local_sq = 0.0f;
    if (lane < n_blocks) {
        const float* blk = vec_smem + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xv = blk[i];
            x8[i] = xv;
            local_sq = fmaf(xv, xv, local_sq);
        }
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
    }

    const float mean_sq = fmaxf(local_sq / static_cast<float>(padded_dim), 1e-12f);
    const float rms = sqrtf(mean_sq);
    if (lane == 0) {
        store_rms_typed(dst_rms, rms_idx, rms, rms_dtype_code);
    }

    uint32_t best_code = 0u;
    uint32_t best_bi = 0u;

    if (lane < n_blocks) {
        const float inv_rms = 1.0f / rms;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x8[i] *= inv_rms;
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

            const float c7 = 2.0f * v[7];
            const float c6 = v[6] - v[7];
            const float c5 = v[5] + c6 - v[7];
            const float c4 = v[4] + c5 - v[7];
            const float c3 = v[3] + c4 - v[7];
            const float c2 = v[2] + c3 - v[7];
            const float c1 = v[1] + c2 - v[7];
            const float c0 = 0.5f * (v[0] + c1 - v[7]);

            const int d0 = kv2_mod_q_device(c0, q_mod);
            const int d1 = kv2_mod_q_device(c1, q_mod);
            const int d2 = kv2_mod_q_device(c2, q_mod);
            const int d3 = kv2_mod_q_device(c3, q_mod);
            const int d4 = kv2_mod_q_device(c4, q_mod);
            const int d5 = kv2_mod_q_device(c5, q_mod);
            const int d6 = kv2_mod_q_device(c6, q_mod);
            const int d7 = kv2_mod_q_device(c7, q_mod);

            const uint32_t q_u = static_cast<uint32_t>(q_mod);
            uint32_t code = static_cast<uint32_t>(d7);
            code = code * q_u + static_cast<uint32_t>(d6);
            code = code * q_u + static_cast<uint32_t>(d5);
            code = code * q_u + static_cast<uint32_t>(d4);
            code = code * q_u + static_cast<uint32_t>(d3);
            code = code * q_u + static_cast<uint32_t>(d2);
            code = code * q_u + static_cast<uint32_t>(d1);
            code = code * q_u + static_cast<uint32_t>(d0);

            float v_hat[8];
            kv2_decode_e8_block_t<0>(code, 1.0f, q_mod, q4_lut, v_hat);

            float mse = 0.0f;
            float max_wrap = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float wrap_d = fabsf(v[i] - v_hat[i]);
                if (wrap_d > max_wrap) max_wrap = wrap_d;
                const float err = x8[i] - v_hat[i] * beta;
                mse = fmaf(err, err, mse);
            }
            if (max_wrap <= 1e-4f) {
                any_no_wrap = true;
            }
            if (mse < best_mse) {
                best_mse = mse;
                best_bi = static_cast<uint32_t>(bi);
                best_code = code;
            }
        }

        // Radial overload clamp when all beta scales wrap modulo q*E8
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

                const int d0 = kv2_mod_q_device(c0, q_mod);
                const int d1 = kv2_mod_q_device(c1, q_mod);
                const int d2 = kv2_mod_q_device(c2, q_mod);
                const int d3 = kv2_mod_q_device(c3, q_mod);
                const int d4 = kv2_mod_q_device(c4, q_mod);
                const int d5 = kv2_mod_q_device(c5, q_mod);
                const int d6 = kv2_mod_q_device(c6, q_mod);
                const int d7 = kv2_mod_q_device(c7, q_mod);

                const uint32_t q_u = static_cast<uint32_t>(q_mod);
                uint32_t code = static_cast<uint32_t>(d7);
                code = code * q_u + static_cast<uint32_t>(d6);
                code = code * q_u + static_cast<uint32_t>(d5);
                code = code * q_u + static_cast<uint32_t>(d4);
                code = code * q_u + static_cast<uint32_t>(d3);
                code = code * q_u + static_cast<uint32_t>(d2);
                code = code * q_u + static_cast<uint32_t>(d1);
                code = code * q_u + static_cast<uint32_t>(d0);

                float vhm[8];
                kv2_decode_e8_block_t<0>(code, 1.0f, q_mod, q4_lut, vhm);

                float mse = 0.0f;
                float max_wrap = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float wrap_d = fabsf(vm[i] - vhm[i]);
                    if (wrap_d > max_wrap) max_wrap = wrap_d;
                    const float err = x8[i] - vhm[i] * b_max;
                    mse = fmaf(err, err, mse);
                }
                if (max_wrap < 1e-4f) {
                    lo = mid;
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_bi = static_cast<uint32_t>(b_max_idx);
                        best_code = code;
                    }
                } else {
                    hi = mid;
                }
            }
        }
    }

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

__global__ void qk_norm_rope_e8_pack_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    const void* __restrict__ cos_cache,
    const void* __restrict__ sin_cache,
    const void* __restrict__ pos_ptr,
    const float4* __restrict__ quats_k_f4,
    const float4* __restrict__ quats_v_f4,
    const float* __restrict__ betas_k,
    const float* __restrict__ betas_v,
    const int2* __restrict__ q4_lut,
    float* __restrict__ q_rot_out,
    uint8_t* __restrict__ k_packed,
    void* __restrict__ k_rms,
    uint8_t* __restrict__ v_packed,
    void* __restrict__ v_rms,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_toks,
    int head_dim,
    int padded_dim,
    int max_seq_len,
    int bpv_k,
    int bpv_v,
    int q_k,
    int bpb_k,
    int q_v,
    int bpb_v,
    int qkv_dtype,
    int q_norm_dtype,
    int k_norm_dtype,
    int rope_dtype,
    int k_rms_dtype,
    int v_rms_dtype,
    int pos_is_i64,
    int rotate_q,
    float norm_eps,
    float weight_offset) {
    // 1 warp (32 lanes) per vector:
    //   item in [0, H_q)              -> Q norm + RoPE + FWHT+SO(4) -> q_rot_out
    //   item in [H_q, H_q + H_kv)     -> K norm + RoPE + FWHT+SO(4) + E8 pack
    //   item in [H_q + H_kv, H_q+2Hk) -> V FWHT+SO(4) + E8 pack
    const int item = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);

    const int64_t start_pos = pos_is_i64
        ? reinterpret_cast<const int64_t*>(pos_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0]);
    const int64_t dst_t = start_pos + m;
    if (dst_t < 0 || dst_t >= max_seq_len) {
        return;
    }

    __shared__ float sh_vec[256];
    const int q_stride_f4 = (padded_dim >> 1);
    const int half = head_dim >> 1;

    if (item < n_q_heads) {
        const int qh = item;
        const int kvh = qh / gqa_ratio;
        const int64_t src_off =
            ((static_cast<int64_t>(b) * m_toks + m) * n_q_heads + qh) * head_dim;

        float local_sq = 0.0f;
        for (int d = lane; d < padded_dim; d += 32) {
            const float xv = (d < head_dim) ? load_rms_typed(q_in, src_off + d, qkv_dtype) : 0.0f;
            sh_vec[d] = xv;
            local_sq = fmaf(xv, xv, local_sq);
        }
        if (q_norm_w != nullptr) {
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
            }
            const float inv_rms = rsqrtf(local_sq / static_cast<float>(head_dim) + norm_eps);
            for (int d = lane; d < head_dim; d += 32) {
                const float w = load_rms_typed(q_norm_w, d, q_norm_dtype) + weight_offset;
                sh_vec[d] *= inv_rms * w;
            }
        }
        __syncwarp();

        // Standard half-split RoPE matching mate/fast_decode.py (_apply_rope)
        const int64_t rope_row = dst_t * head_dim;
        for (int d = lane; d < half; d += 32) {
            const float a = sh_vec[d];
            const float b_v = sh_vec[d + half];
            const float c0 = load_rms_typed(cos_cache, rope_row + d, rope_dtype);
            const float s0 = load_rms_typed(sin_cache, rope_row + d, rope_dtype);
            const float c1 = load_rms_typed(cos_cache, rope_row + d + half, rope_dtype);
            const float s1 = load_rms_typed(sin_cache, rope_row + d + half, rope_dtype);
            sh_vec[d] = a * c0 - b_v * s0;
            sh_vec[d + half] = b_v * c1 + a * s1;
        }
        __syncwarp();

        if (rotate_q) {
            const float4* qk_head = quats_k_f4 + static_cast<int64_t>(kvh) * q_stride_f4;
            kv2_warp_rotate_smem<false, true>(sh_vec, qk_head, padded_dim, lane);
            __syncwarp();
        }

        const int64_t dst_off =
            ((static_cast<int64_t>(b) * n_q_heads + qh) * m_toks + m) * padded_dim;
        for (int d = lane; d < padded_dim; d += 32) {
            q_rot_out[dst_off + d] = sh_vec[d];
        }
    } else if (item < n_q_heads + n_kv_heads) {
        const int kvh = item - n_q_heads;
        const int64_t src_off =
            ((static_cast<int64_t>(b) * m_toks + m) * n_kv_heads + kvh) * head_dim;

        float local_sq = 0.0f;
        for (int d = lane; d < padded_dim; d += 32) {
            const float xv = (d < head_dim) ? load_rms_typed(k_in, src_off + d, qkv_dtype) : 0.0f;
            sh_vec[d] = xv;
            local_sq = fmaf(xv, xv, local_sq);
        }
        if (k_norm_w != nullptr) {
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, delta);
            }
            const float inv_rms = rsqrtf(local_sq / static_cast<float>(head_dim) + norm_eps);
            for (int d = lane; d < head_dim; d += 32) {
                const float w = load_rms_typed(k_norm_w, d, k_norm_dtype) + weight_offset;
                sh_vec[d] *= inv_rms * w;
            }
        }
        __syncwarp();

        const int64_t rope_row = dst_t * head_dim;
        for (int d = lane; d < half; d += 32) {
            const float a = sh_vec[d];
            const float b_v = sh_vec[d + half];
            const float c0 = load_rms_typed(cos_cache, rope_row + d, rope_dtype);
            const float s0 = load_rms_typed(sin_cache, rope_row + d, rope_dtype);
            const float c1 = load_rms_typed(cos_cache, rope_row + d + half, rope_dtype);
            const float s1 = load_rms_typed(sin_cache, rope_row + d + half, rope_dtype);
            sh_vec[d] = a * c0 - b_v * s0;
            sh_vec[d + half] = b_v * c1 + a * s1;
        }
        __syncwarp();

        const float4* qk_head = quats_k_f4 + static_cast<int64_t>(kvh) * q_stride_f4;
        kv2_warp_rotate_smem<false, true>(sh_vec, qk_head, padded_dim, lane);
        __syncwarp();

        const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
        const int64_t rms_idx = kv_head_idx * static_cast<int64_t>(max_seq_len) + dst_t;
        uint8_t* dst_row = k_packed + rms_idx * bpv_k;
        kv2_e8_encode_pack_warp(
            sh_vec, betas_k, q4_lut, dst_row, k_rms, rms_idx,
            padded_dim, q_k, bpb_k, k_rms_dtype, lane);
    } else {
        const int kvh = item - (n_q_heads + n_kv_heads);
        const int64_t src_off =
            ((static_cast<int64_t>(b) * m_toks + m) * n_kv_heads + kvh) * head_dim;

        for (int d = lane; d < padded_dim; d += 32) {
            sh_vec[d] = (d < head_dim) ? load_rms_typed(v_in, src_off + d, qkv_dtype) : 0.0f;
        }
        __syncwarp();

        const float4* qv_head = quats_v_f4 + static_cast<int64_t>(kvh) * q_stride_f4;
        kv2_warp_rotate_smem<false, true>(sh_vec, qv_head, padded_dim, lane);
        __syncwarp();

        const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
        const int64_t rms_idx = kv_head_idx * static_cast<int64_t>(max_seq_len) + dst_t;
        uint8_t* dst_row = v_packed + rms_idx * bpv_v;
        kv2_e8_encode_pack_warp(
            sh_vec, betas_v, q4_lut, dst_row, v_rms, rms_idx,
            padded_dim, q_v, bpb_v, v_rms_dtype, lane);
    }
}

torch::Tensor mate_cuda_qk_norm_rope_e8_pack(
    torch::Tensor q_in,
    torch::Tensor k_in,
    torch::Tensor v_in,
    c10::optional<torch::Tensor> q_norm_w,
    c10::optional<torch::Tensor> k_norm_w,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor pos_t,
    torch::Tensor quats_k,
    torch::Tensor quats_v,
    torch::Tensor betas_k,
    torch::Tensor betas_v,
    torch::Tensor k_packed,
    torch::Tensor k_rms,
    torch::Tensor v_packed,
    torch::Tensor v_rms,
    int64_t q_k,
    int64_t bpb_k,
    int64_t q_v,
    int64_t bpb_v,
    double norm_eps = 1e-6,
    double weight_offset = 0.0,
    bool rotate_q = true,
    c10::optional<torch::Tensor> q4_lut = c10::nullopt,
    c10::optional<torch::Tensor> q_rot_out_opt = c10::nullopt) {
    TORCH_CHECK(q_in.is_cuda() && k_in.is_cuda() && v_in.is_cuda(), "q/k/v must be CUDA");
    TORCH_CHECK(cos_cache.is_cuda() && sin_cache.is_cuda(), "cos/sin caches must be CUDA");
    TORCH_CHECK(pos_t.is_cuda() && pos_t.numel() == 1, "pos_t must be a 1-element CUDA tensor");
    TORCH_CHECK(quats_k.is_cuda() && quats_v.is_cuda(), "quats must be CUDA");
    TORCH_CHECK(betas_k.is_cuda() && betas_v.is_cuda(), "betas must be CUDA");
    TORCH_CHECK(k_packed.is_cuda() && v_packed.is_cuda(), "k_packed/v_packed must be CUDA");
    TORCH_CHECK(k_rms.is_cuda() && v_rms.is_cuda(), "k_rms/v_rms must be CUDA");

    TORCH_CHECK(q_in.dim() == 4 && k_in.dim() == 4 && v_in.dim() == 4,
                "q/k/v must have shape [B, M, H, D]");
    TORCH_CHECK(q_in.scalar_type() == k_in.scalar_type() &&
                q_in.scalar_type() == v_in.scalar_type(),
                "q, k, v must share the same dtype");
    TORCH_CHECK(cos_cache.scalar_type() == sin_cache.scalar_type(),
                "cos_cache and sin_cache must share the same dtype");
    TORCH_CHECK(pos_t.scalar_type() == torch::kInt64 || pos_t.scalar_type() == torch::kInt32,
                "pos_t must be int64 or int32");
    TORCH_CHECK(k_packed.is_contiguous() && v_packed.is_contiguous() &&
                k_rms.is_contiguous() && v_rms.is_contiguous(),
                "packed and rms destination buffers must be contiguous");

    const int64_t batch_sz = q_in.size(0);
    const int64_t m_toks = q_in.size(1);
    const int64_t n_q_heads = q_in.size(2);
    const int64_t head_dim = q_in.size(3);
    const int64_t n_kv_heads = k_in.size(2);
    const int64_t max_seq_len = k_packed.size(2);
    const int64_t bpv_k = k_packed.size(3);
    const int64_t bpv_v = v_packed.size(3);

    int64_t padded_dim = 64;
    while (padded_dim < head_dim) padded_dim <<= 1;

    TORCH_CHECK(head_dim >= 2 && (head_dim % 2) == 0 && padded_dim <= 256,
                "head_dim must be even and padded_dim in {64, 128, 256}");
    TORCH_CHECK(n_kv_heads > 0 && (n_q_heads % n_kv_heads) == 0,
                "H_q must be divisible by H_kv");
    TORCH_CHECK(k_in.size(0) == batch_sz && k_in.size(1) == m_toks && k_in.size(3) == head_dim &&
                v_in.size(0) == batch_sz && v_in.size(1) == m_toks &&
                v_in.size(2) == n_kv_heads && v_in.size(3) == head_dim,
                "q/k/v shape mismatch");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.contiguous();
    auto k_c = k_in.contiguous();
    auto v_c = v_in.contiguous();
    auto cos_c = cos_cache.contiguous();
    auto sin_c = sin_cache.contiguous();
    auto pos_c = pos_t.contiguous();
    auto qk_c = quats_k.contiguous();
    auto qv_c = quats_v.contiguous();
    auto bk_c = betas_k.contiguous();
    auto bv_c = betas_v.contiguous();

    if ((reinterpret_cast<uintptr_t>(qk_c.data_ptr<float>()) & 15u) != 0u) qk_c = qk_c.clone();
    if ((reinterpret_cast<uintptr_t>(qv_c.data_ptr<float>()) & 15u) != 0u) qv_c = qv_c.clone();

    const void* qn_ptr = nullptr;
    int qn_dtype = 0;
    torch::Tensor qn_c;
    if (q_norm_w.has_value() && q_norm_w.value().defined() && q_norm_w.value().numel() > 0) {
        qn_c = q_norm_w.value().contiguous();
        TORCH_CHECK(qn_c.is_cuda() && qn_c.numel() == head_dim, "q_norm_w length must match D");
        qn_dtype = scalar_type_to_code(qn_c.scalar_type());
        qn_ptr = qn_c.data_ptr();
    }

    const void* kn_ptr = nullptr;
    int kn_dtype = 0;
    torch::Tensor kn_c;
    if (k_norm_w.has_value() && k_norm_w.value().defined() && k_norm_w.value().numel() > 0) {
        kn_c = k_norm_w.value().contiguous();
        TORCH_CHECK(kn_c.is_cuda() && kn_c.numel() == head_dim, "k_norm_w length must match D");
        kn_dtype = scalar_type_to_code(kn_c.scalar_type());
        kn_ptr = kn_c.data_ptr();
    }

    const int2* lut_ptr = nullptr;
    torch::Tensor lut_c;
    if (q4_lut.has_value() && q4_lut.value().defined() && q4_lut.value().numel() > 0) {
        lut_c = q4_lut.value().contiguous();
        TORCH_CHECK(lut_c.is_cuda() && lut_c.scalar_type() == torch::kInt8 &&
                    lut_c.numel() == 65536 * 8,
                    "q4_lut must be CUDA int8[65536, 8]");
        lut_ptr = reinterpret_cast<const int2*>(lut_c.data_ptr<int8_t>());
    }

    torch::Tensor q_rot_out;
    if (q_rot_out_opt.has_value() && q_rot_out_opt.value().defined() &&
        q_rot_out_opt.value().is_contiguous() &&
        q_rot_out_opt.value().scalar_type() == torch::kFloat32 &&
        q_rot_out_opt.value().sizes() ==
            c10::IntArrayRef({batch_sz, n_q_heads, m_toks, padded_dim})) {
        q_rot_out = q_rot_out_opt.value();
    } else {
        q_rot_out = torch::empty(
            {batch_sz, n_q_heads, m_toks, padded_dim},
            q_c.options().dtype(torch::kFloat32));
    }

    if (batch_sz == 0 || m_toks == 0 || n_q_heads == 0) {
        return q_rot_out;
    }

    const int qkv_dtype = scalar_type_to_code(q_c.scalar_type());
    const int rope_dtype = scalar_type_to_code(cos_c.scalar_type());
    const int k_rms_dtype = scalar_type_to_code(k_rms.scalar_type());
    const int v_rms_dtype = scalar_type_to_code(v_rms.scalar_type());
    const int pos_is_i64 = (pos_c.scalar_type() == torch::kInt64) ? 1 : 0;
    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(
        static_cast<unsigned int>(n_q_heads + 2 * n_kv_heads),
        static_cast<unsigned int>(m_toks),
        static_cast<unsigned int>(batch_sz));

    qk_norm_rope_e8_pack_kernel<<<grid, 32, 0, stream>>>(
        q_c.data_ptr(),
        k_c.data_ptr(),
        v_c.data_ptr(),
        qn_ptr,
        kn_ptr,
        cos_c.data_ptr(),
        sin_c.data_ptr(),
        pos_c.data_ptr(),
        reinterpret_cast<const float4*>(qk_c.data_ptr<float>()),
        reinterpret_cast<const float4*>(qv_c.data_ptr<float>()),
        bk_c.data_ptr<float>(),
        bv_c.data_ptr<float>(),
        lut_ptr,
        q_rot_out.data_ptr<float>(),
        k_packed.data_ptr<uint8_t>(),
        k_rms.data_ptr(),
        v_packed.data_ptr<uint8_t>(),
        v_rms.data_ptr(),
        static_cast<int>(n_q_heads),
        static_cast<int>(n_kv_heads),
        gqa_ratio,
        static_cast<int>(m_toks),
        static_cast<int>(head_dim),
        static_cast<int>(padded_dim),
        static_cast<int>(max_seq_len),
        static_cast<int>(bpv_k),
        static_cast<int>(bpv_v),
        static_cast<int>(q_k),
        static_cast<int>(bpb_k),
        static_cast<int>(q_v),
        static_cast<int>(bpb_v),
        qkv_dtype,
        qn_dtype,
        kn_dtype,
        rope_dtype,
        k_rms_dtype,
        v_rms_dtype,
        pos_is_i64,
        rotate_q ? 1 : 0,
        static_cast<float>(norm_eps),
        static_cast<float>(weight_offset));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return q_rot_out;
}

// ===========================================================================
// Piece 2: mate_cuda_kvarn_decode_attn
//   Split-KV GQA KVarN decode & M_Q=1..8 causal verify attention:
//     - Reads packed K4/V2, K4/V4, or K2/V2 tiles + FP16 sinks + FP16 tail
//       in ONE fused kernel (plus optional Stage-2 merge when num_splits > 1).
//     - Branchless bit-unpack + algebraic scale absorption:
//         * Per-channel K scale (k_s_abs) folded into q_fwht once per tile
//         * Per-channel K zero-point bias b_q = dot(q_fwht, k_z_abs) once per tile
//         * Per-token V scale (v_s_abs) folded into softmax weight P
//         * Per-channel V VarN scale (v_s2) applied once per tile epilogue
//     - Inline FWHT on Q prologue and quantized V accumulator epilogue.
//     - Inline causal mask + GPU seq_len_t / pos_t (100% CUDA-Graph safe).
// ===========================================================================

static constexpr int KV2_KVARN_THREADS = 128;

template <int BITS>
__device__ __forceinline__ void kv2_unpack_u_8(
    const uint8_t* __restrict__ row, int blk, float out[8]) {
    if constexpr (BITS == 4) {
        const uint32_t w = load_u32_le(row, blk * 4);
        out[0] = static_cast<float>(w & 0xFu);
        out[1] = static_cast<float>((w >> 4) & 0xFu);
        out[2] = static_cast<float>((w >> 8) & 0xFu);
        out[3] = static_cast<float>((w >> 12) & 0xFu);
        out[4] = static_cast<float>((w >> 16) & 0xFu);
        out[5] = static_cast<float>((w >> 20) & 0xFu);
        out[6] = static_cast<float>((w >> 24) & 0xFu);
        out[7] = static_cast<float>((w >> 28) & 0xFu);
    } else {
        const uint32_t w = load_u16_le(row, blk * 2);
        out[0] = static_cast<float>(w & 0x3u);
        out[1] = static_cast<float>((w >> 2) & 0x3u);
        out[2] = static_cast<float>((w >> 4) & 0x3u);
        out[3] = static_cast<float>((w >> 6) & 0x3u);
        out[4] = static_cast<float>((w >> 8) & 0x3u);
        out[5] = static_cast<float>((w >> 10) & 0x3u);
        out[6] = static_cast<float>((w >> 12) & 0x3u);
        out[7] = static_cast<float>((w >> 14) & 0x3u);
    }
}

template <int K_BITS, int V_BITS, int M_Q>
__global__ void __launch_bounds__(128, 4) kvarn_decode_attn_kernel(
    const void* __restrict__ q_in,
    const uint8_t* __restrict__ k_packed,
    const __half* __restrict__ k_s_abs,
    const __half* __restrict__ k_z_abs,
    const __half* __restrict__ k_s2,
    const uint8_t* __restrict__ v_packed,
    const __half* __restrict__ v_s_abs,
    const __half* __restrict__ v_z_abs,
    const __half* __restrict__ v_s2,
    const __half* __restrict__ k_sink,
    const __half* __restrict__ v_sink,
    const __half* __restrict__ k_tail,
    const __half* __restrict__ v_tail,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ pos_ptr,
    float* __restrict__ out_or_partial,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_q_runtime,
    int head_dim,
    int padded_dim,
    int tile_size,
    int max_tiles,
    int n_sink_cap,
    int tail_cap,
    int max_seq_len,
    int k_packed_bytes,
    int v_packed_bytes,
    int bypass_quant,
    int q_dtype_code,
    int seq_len_is_i64,
    int pos_is_provided,
    int pos_is_i64,
    int num_splits,
    float attn_scale) {
    constexpr int G_TILE = (M_Q == 1) ? 4 : ((M_Q == 2) ? 2 : 1);
    constexpr int P_CAP = G_TILE * M_Q;

    const int kvh = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int lanes_per_tok = (padded_dim <= 64) ? 8 : ((padded_dim <= 128) ? 16 : 32);
    const int n_toks = KV2_KVARN_THREADS / lanes_per_tok;
    const int grp = tid / lanes_per_tok;
    const int lane_t = tid & (lanes_per_tok - 1);
    const int n_blocks = padded_dim >> 3;
    const bool valid_blk = (lane_t < n_blocks);

    const int64_t raw_seq = seq_len_is_i64
        ? reinterpret_cast<const int64_t*>(seq_len_ptr)[0]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(seq_len_ptr)[0]);
    const int seq_len = static_cast<int>(
        raw_seq < 0 ? 0 : (raw_seq > max_seq_len ? max_seq_len : raw_seq));

    const int start_pos = pos_is_provided
        ? static_cast<int>(pos_is_i64
            ? reinterpret_cast<const int64_t*>(pos_ptr)[0]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0]))
        : (seq_len - m_q_runtime);

    // Chronological token layout: [0, sink_len) | [sink_len, sink_len + n_tiles*B) | tail
    const int sink_len = bypass_quant ? 0 : (seq_len < n_sink_cap ? seq_len : n_sink_cap);
    const int rem_after_sink = seq_len - sink_len;
    const int n_tiles = bypass_quant ? 0 : (rem_after_sink / tile_size);
    const int tail_len = bypass_quant ? seq_len : (rem_after_sink - n_tiles * tile_size);
    const int tail_global_base = sink_len + n_tiles * tile_size;

    // Partition quantized tiles, sinks, and tail cleanly across splits
    const int tile_start = (n_tiles * split_id) / num_splits;
    const int tile_end = (n_tiles * (split_id + 1)) / num_splits;
    const int my_sink_len = (split_id == 0) ? sink_len : 0;
    int my_tail_start = 0;
    int my_tail_end = 0;
    if (bypass_quant) {
        my_tail_start = (tail_len * split_id) / num_splits;
        my_tail_end = (tail_len * (split_id + 1)) / num_splits;
    } else if (split_id == (num_splits - 1)) {
        my_tail_start = 0;
        my_tail_end = tail_len;
    }

    const int64_t kv_head_idx = static_cast<int64_t>(b) * n_kv_heads + kvh;
    const int64_t tile_head_off = kv_head_idx * static_cast<int64_t>(max_tiles);

    __shared__ float sh_q_orig[P_CAP * 256];
    __shared__ float sh_q_fwht[P_CAP * 256];
    __shared__ float sh_q_tilde[P_CAP * 256];
    __shared__ float sh_acc[KV2_KVARN_THREADS * 8];
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];
    __shared__ float sh_w[16];
    __shared__ float sh_bq[P_CAP];
    __shared__ float sh_qvec[256];
    __shared__ float sh_qm;
    __shared__ float sh_ql;
    __shared__ float sh_cw_q;
    __shared__ float sh_cw_fp;

    for (int g_base = 0; g_base < gqa_ratio; g_base += G_TILE) {
        int g_cnt = gqa_ratio - g_base;
        if (g_cnt > G_TILE) g_cnt = G_TILE;
        const int p_cnt = g_cnt * m_q_runtime;

        // Load original queries (zero-padded to padded_dim) into sh_q_orig and sh_q_fwht
        for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
            const int64_t qh_global =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
            for (int qm = 0; qm < m_q_runtime; ++qm) {
                const int p_idx = g_loc * M_Q + qm;
                const int64_t src_off = (qh_global * m_q_runtime + qm) * head_dim;
                float* dst_orig = sh_q_orig + p_idx * padded_dim;
                float* dst_fwht = sh_q_fwht + p_idx * padded_dim;
                for (int d = tid; d < padded_dim; d += KV2_KVARN_THREADS) {
                    const float qv = (d < head_dim)
                        ? load_rms_typed(q_in, src_off + d, q_dtype_code)
                        : 0.0f;
                    dst_orig[d] = qv;
                    dst_fwht[d] = qv;
                }
            }
        }
        __syncthreads();

        // Inline forward FWHT on sh_q_fwht when this split has quantized tiles
        if (tile_start < tile_end) {
            for (int idx = warp_id; idx < p_cnt; idx += 4) {
                const int g_loc = idx / m_q_runtime;
                const int qm = idx - g_loc * m_q_runtime;
                const int p_idx = g_loc * M_Q + qm;
                kv2_warp_rotate_smem<false, false>(
                    sh_q_fwht + p_idx * padded_dim, nullptr, padded_dim, lane);
            }
            __syncthreads();
        }

        // Accumulators for quantized tiles (in FWHT space, per token-group grp)
        float glob_acc[P_CAP][8];
        float glob_m[P_CAP];
        float glob_l[P_CAP];
        #pragma unroll
        for (int p = 0; p < P_CAP; ++p) {
            glob_m[p] = -1e30f;
            glob_l[p] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                glob_acc[p][i] = 0.0f;
            }
        }

        // ---- Phase 1: Quantized KVarN Tiles (FWHT space) ----
        for (int ti = tile_start; ti < tile_end; ++ti) {
            const int tile_t_base = sink_len + ti * tile_size;
            if (tile_t_base > start_pos + m_q_runtime - 1) {
                break;
            }

            const int64_t t_idx = tile_head_off + ti;
            const __half* ks_abs_row = k_s_abs + t_idx * padded_dim;
            const __half* kz_abs_row = k_z_abs + t_idx * padded_dim;
            const __half* ks2_row = k_s2 + t_idx * tile_size;
            const __half* vs_abs_row = v_s_abs + t_idx * tile_size;
            const __half* vz_abs_row = v_z_abs + t_idx * tile_size;
            const __half* vs2_row = v_s2 + t_idx * padded_dim;
            const uint8_t* kp_tile = k_packed + (t_idx * tile_size) * k_packed_bytes;
            const uint8_t* vp_tile = v_packed + (t_idx * tile_size) * v_packed_bytes;

            // Tile prologue: fold k_s_abs into q_fwht and compute scalar b_q = dot(q_fwht, k_z_abs)
            for (int p = 0; p < P_CAP; ++p) {
                const int g_loc = p / M_Q;
                const int qm = p - g_loc * M_Q;
                if (g_loc < g_cnt && qm < m_q_runtime) {
                    const float* qf_row = sh_q_fwht + p * padded_dim;
                    float* qt_row = sh_q_tilde + p * padded_dim;
                    float bq_part = 0.0f;
                    for (int d = tid; d < padded_dim; d += KV2_KVARN_THREADS) {
                        const float qv = qf_row[d];
                        qt_row[d] = qv * __half2float(ks_abs_row[d]);
                        bq_part = fmaf(qv, __half2float(kz_abs_row[d]), bq_part);
                    }
                    #pragma unroll
                    for (int delta = 16; delta > 0; delta >>= 1) {
                        bq_part += __shfl_xor_sync(0xFFFFFFFFu, bq_part, delta);
                    }
                    if (lane == 0) {
                        sh_m[warp_id] = bq_part;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        sh_bq[p] = sh_m[0] + sh_m[1] + sh_m[2] + sh_m[3];
                    }
                    __syncthreads();
                } else {
                    if (tid == 0) {
                        sh_bq[p] = 0.0f;
                    }
                }
            }

            // Per-tile accumulators (so v_s2 is multiplied ONCE in tile epilogue)
            float tile_acc[P_CAP][8];
            float tile_m[P_CAP];
            float tile_l[P_CAP];
            float tile_z[P_CAP];
            #pragma unroll
            for (int p = 0; p < P_CAP; ++p) {
                tile_m[p] = -1e30f;
                tile_l[p] = 0.0f;
                tile_z[p] = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tile_acc[p][i] = 0.0f;
                }
            }

            // Tile token loop: ZERO __syncthreads(), 1 FMA/element for K and V
            for (int loc_base = 0; loc_base < tile_size; loc_base += n_toks) {
                const int loc = loc_base + grp;
                const bool active_loc = (loc < tile_size);
                const int t_global = tile_t_base + loc;

                float k8[8];
                if (active_loc && valid_blk) {
                    kv2_unpack_u_8<K_BITS>(
                        kp_tile + static_cast<int64_t>(loc) * k_packed_bytes, lane_t, k8);
                }

                const float k_mult = active_loc
                    ? (__half2float(ks2_row[loc]) * attn_scale)
                    : 0.0f;

                float score[P_CAP];
                #pragma unroll
                for (int p = 0; p < P_CAP; ++p) {
                    const int g_loc = p / M_Q;
                    const int qm = p - g_loc * M_Q;
                    const bool pair_ok = (g_loc < g_cnt) && (qm < m_q_runtime);
                    float dot = 0.0f;
                    if (pair_ok && active_loc && valid_blk) {
                        const float* qt_blk = sh_q_tilde + p * padded_dim + lane_t * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dot = fmaf(qt_blk[i], k8[i], dot);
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
                    score[p] = (t_global <= start_pos + qm)
                        ? ((dot + sh_bq[p]) * k_mult)
                        : -1e30f;
                }

                if (active_loc) {
                    bool need_v = false;
                    #pragma unroll
                    for (int p = 0; p < P_CAP; ++p) {
                        const int g_loc = p / M_Q;
                        const int qm = p - g_loc * M_Q;
                        if (g_loc < g_cnt && qm < m_q_runtime && t_global <= start_pos + qm) {
                            const float ref_m = fmaxf(glob_m[p], tile_m[p]);
                            if ((glob_l[p] == 0.0f && tile_l[p] == 0.0f) ||
                                (score[p] - ref_m) >= -11.5f) {
                                need_v = true;
                            }
                        }
                    }

                    if (need_v) {
                        float v8[8];
                        if (valid_blk) {
                            kv2_unpack_u_8<V_BITS>(
                                vp_tile + static_cast<int64_t>(loc) * v_packed_bytes, lane_t, v8);
                        }
                        const float vs_a = __half2float(vs_abs_row[loc]);
                        const float vz_a = __half2float(vz_abs_row[loc]);

                        #pragma unroll
                        for (int p = 0; p < P_CAP; ++p) {
                            const int g_loc = p / M_Q;
                            const int qm = p - g_loc * M_Q;
                            if (g_loc < g_cnt && qm < m_q_runtime && t_global <= start_pos + qm) {
                                float alpha = 1.0f;
                                float w_exp = 1.0f;
                                if (tile_l[p] == 0.0f) {
                                    tile_m[p] = score[p];
                                    tile_l[p] = 1.0f;
                                    alpha = 0.0f;
                                } else if (score[p] > tile_m[p]) {
                                    alpha = expf(tile_m[p] - score[p]);
                                    tile_m[p] = score[p];
                                    tile_l[p] = tile_l[p] * alpha + 1.0f;
                                } else {
                                    w_exp = expf(score[p] - tile_m[p]);
                                    tile_l[p] += w_exp;
                                }
                                const float w_s = w_exp * vs_a;
                                tile_z[p] = fmaf(tile_z[p], alpha, w_exp * vz_a);
                                if (valid_blk) {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        tile_acc[p][i] = fmaf(tile_acc[p][i], alpha, w_s * v8[i]);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Tile epilogue: apply v_s2[d] ONCE and merge into glob_acc (FWHT space)
            float vs2_8[8];
            if (valid_blk) {
                const __half* p_vs2 = vs2_row + lane_t * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vs2_8[i] = __half2float(p_vs2[i]);
                }
            }
            #pragma unroll
            for (int p = 0; p < P_CAP; ++p) {
                if (tile_l[p] > 0.0f) {
                    if (glob_l[p] == 0.0f) {
                        glob_m[p] = tile_m[p];
                        glob_l[p] = tile_l[p];
                        if (valid_blk) {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                glob_acc[p][i] = (tile_acc[p][i] + tile_z[p]) * vs2_8[i];
                            }
                        }
                    } else {
                        const float new_m = fmaxf(glob_m[p], tile_m[p]);
                        const float c_glob = expf(glob_m[p] - new_m);
                        const float c_tile = expf(tile_m[p] - new_m);
                        glob_m[p] = new_m;
                        glob_l[p] = glob_l[p] * c_glob + tile_l[p] * c_tile;
                        if (valid_blk) {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float tv = (tile_acc[p][i] + tile_z[p]) * vs2_8[i];
                                glob_acc[p][i] = fmaf(glob_acc[p][i], c_glob, c_tile * tv);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        // ---- Phase 2: FP16 Sinks & FP16 Tail (original space, per token-group grp) ----
        float fp_acc[P_CAP][8];
        float fp_m[P_CAP];
        float fp_l[P_CAP];
        #pragma unroll
        for (int p = 0; p < P_CAP; ++p) {
            fp_m[p] = -1e30f;
            fp_l[p] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                fp_acc[p][i] = 0.0f;
            }
        }

        // 2A: FP16 Sinks (assigned to split 0)
        if (my_sink_len > 0 && k_sink != nullptr && v_sink != nullptr) {
            const __half* ks_head = k_sink + kv_head_idx * static_cast<int64_t>(n_sink_cap) * head_dim;
            const __half* vs_head = v_sink + kv_head_idx * static_cast<int64_t>(n_sink_cap) * head_dim;
            for (int s_base = 0; s_base < my_sink_len; s_base += n_toks) {
                const int si = s_base + grp;
                const bool active_s = (si < my_sink_len);
                float k8[8];
                if (active_s && valid_blk) {
                    const int d0 = lane_t * 8;
                    const __half* kr = ks_head + static_cast<int64_t>(si) * head_dim;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        k8[i] = (d0 + i < head_dim) ? __half2float(kr[d0 + i]) : 0.0f;
                    }
                }
                float score[P_CAP];
                #pragma unroll
                for (int p = 0; p < P_CAP; ++p) {
                    const int g_loc = p / M_Q;
                    const int qm = p - g_loc * M_Q;
                    const bool pair_ok = (g_loc < g_cnt) && (qm < m_q_runtime);
                    float dot = 0.0f;
                    if (pair_ok && active_s && valid_blk) {
                        const float* qo_blk = sh_q_orig + p * padded_dim + lane_t * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dot = fmaf(qo_blk[i], k8[i], dot);
                        }
                    }
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                    if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                    score[p] = (si <= start_pos + qm) ? (dot * attn_scale) : -1e30f;
                }
                if (active_s) {
                    float v8[8];
                    if (valid_blk) {
                        const int d0 = lane_t * 8;
                        const __half* vr = vs_head + static_cast<int64_t>(si) * head_dim;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            v8[i] = (d0 + i < head_dim) ? __half2float(vr[d0 + i]) : 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int p = 0; p < P_CAP; ++p) {
                        const int g_loc = p / M_Q;
                        const int qm = p - g_loc * M_Q;
                        if (g_loc < g_cnt && qm < m_q_runtime && si <= start_pos + qm) {
                            float alpha = 1.0f;
                            float w_exp = 1.0f;
                            if (fp_l[p] == 0.0f) {
                                fp_m[p] = score[p];
                                fp_l[p] = 1.0f;
                                alpha = 0.0f;
                            } else if (score[p] > fp_m[p]) {
                                alpha = expf(fp_m[p] - score[p]);
                                fp_m[p] = score[p];
                                fp_l[p] = fp_l[p] * alpha + 1.0f;
                            } else {
                                w_exp = expf(score[p] - fp_m[p]);
                                fp_l[p] += w_exp;
                            }
                            if (valid_blk) {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    fp_acc[p][i] = fmaf(fp_acc[p][i], alpha, w_exp * v8[i]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2B: FP16 Tail Pool (or full FP16 cache when bypass_quant == 1)
        if (my_tail_start < my_tail_end && k_tail != nullptr && v_tail != nullptr) {
            const __half* kt_head = k_tail + kv_head_idx * static_cast<int64_t>(tail_cap) * head_dim;
            const __half* vt_head = v_tail + kv_head_idx * static_cast<int64_t>(tail_cap) * head_dim;
            for (int j_base = my_tail_start; j_base < my_tail_end; j_base += n_toks) {
                const int j = j_base + grp;
                const bool active_j = (j < my_tail_end);
                const int t_global = tail_global_base + j;

                float k8[8];
                if (active_j && valid_blk) {
                    const int d0 = lane_t * 8;
                    const __half* kr = kt_head + static_cast<int64_t>(j) * head_dim;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        k8[i] = (d0 + i < head_dim) ? __half2float(kr[d0 + i]) : 0.0f;
                    }
                }
                float score[P_CAP];
                #pragma unroll
                for (int p = 0; p < P_CAP; ++p) {
                    const int g_loc = p / M_Q;
                    const int qm = p - g_loc * M_Q;
                    const bool pair_ok = (g_loc < g_cnt) && (qm < m_q_runtime);
                    float dot = 0.0f;
                    if (pair_ok && active_j && valid_blk) {
                        const float* qo_blk = sh_q_orig + p * padded_dim + lane_t * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dot = fmaf(qo_blk[i], k8[i], dot);
                        }
                    }
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    if (lanes_per_tok >= 16) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                    if (lanes_per_tok >= 32) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                    score[p] = (t_global <= start_pos + qm) ? (dot * attn_scale) : -1e30f;
                }
                if (active_j) {
                    float v8[8];
                    if (valid_blk) {
                        const int d0 = lane_t * 8;
                        const __half* vr = vt_head + static_cast<int64_t>(j) * head_dim;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            v8[i] = (d0 + i < head_dim) ? __half2float(vr[d0 + i]) : 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int p = 0; p < P_CAP; ++p) {
                        const int g_loc = p / M_Q;
                        const int qm = p - g_loc * M_Q;
                        if (g_loc < g_cnt && qm < m_q_runtime && t_global <= start_pos + qm) {
                            float alpha = 1.0f;
                            float w_exp = 1.0f;
                            if (fp_l[p] == 0.0f) {
                                fp_m[p] = score[p];
                                fp_l[p] = 1.0f;
                                alpha = 0.0f;
                            } else if (score[p] > fp_m[p]) {
                                alpha = expf(fp_m[p] - score[p]);
                                fp_m[p] = score[p];
                                fp_l[p] = fp_l[p] * alpha + 1.0f;
                            } else {
                                w_exp = expf(score[p] - fp_m[p]);
                                fp_l[p] += w_exp;
                            }
                            if (valid_blk) {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    fp_acc[p][i] = fmaf(fp_acc[p][i], alpha, w_exp * v8[i]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Phase 3: Merge quantized (unrotated via FWHT) + FP16 (original space) per (g_loc, qm) ----
        for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
            const int64_t qh_global =
                static_cast<int64_t>(b) * n_q_heads + kvh * gqa_ratio + g_base + g_loc;
            for (int qm = 0; qm < m_q_runtime; ++qm) {
                const int p_idx = g_loc * M_Q + qm;
                const int64_t q_slot = qh_global * m_q_runtime + qm;

                // Step 3A: Reduce quantized groups across n_toks and unrotate via inline FWHT
                if (lane_t == 0) {
                    sh_m[grp] = glob_m[p_idx];
                    sh_l[grp] = glob_l[p_idx];
                }
                if (valid_blk) {
                    float* dst_sh = sh_acc + grp * padded_dim + lane_t * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst_sh[i] = glob_acc[p_idx][i];
                    }
                }
                __syncthreads();

                if (tid < 32) {
                    const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
                    const float my_m = has_g ? sh_m[tid] : -1e30f;
                    const float my_l = has_g ? sh_l[tid] : 0.0f;
                    float m_q = my_m;
                    #pragma unroll
                    for (int delta = 8; delta > 0; delta >>= 1) {
                        m_q = fmaxf(m_q, __shfl_xor_sync(0xFFFFFFFFu, m_q, delta));
                    }
                    const float my_w = has_g ? expf(my_m - m_q) : 0.0f;
                    float l_q = my_l * my_w;
                    #pragma unroll
                    for (int delta = 8; delta > 0; delta >>= 1) {
                        l_q += __shfl_xor_sync(0xFFFFFFFFu, l_q, delta);
                    }
                    if (tid < n_toks) sh_w[tid] = my_w;
                    if (tid == 0) {
                        sh_qm = m_q;
                        sh_ql = l_q;
                    }
                }
                __syncthreads();

                if (sh_ql > 0.0f) {
                    for (int d = tid; d < padded_dim; d += KV2_KVARN_THREADS) {
                        float v = 0.0f;
                        for (int gg = 0; gg < n_toks; ++gg) {
                            v = fmaf(sh_acc[gg * padded_dim + d], sh_w[gg], v);
                        }
                        sh_qvec[d] = v;
                    }
                    __syncthreads();
                    // Linearity of FWHT: unrotate the combined quantized V accumulator once.
                    if (tid < 32) {
                        kv2_warp_rotate_smem<true, false>(sh_qvec, nullptr, padded_dim, lane);
                    }
                    __syncthreads();
                } else {
                    for (int d = tid; d < padded_dim; d += KV2_KVARN_THREADS) {
                        sh_qvec[d] = 0.0f;
                    }
                    __syncthreads();
                }

                // Step 3B: Reduce FP16 (sink + tail) groups across n_toks in original space
                if (lane_t == 0) {
                    sh_m[grp] = fp_m[p_idx];
                    sh_l[grp] = fp_l[p_idx];
                }
                if (valid_blk) {
                    float* dst_sh = sh_acc + grp * padded_dim + lane_t * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst_sh[i] = fp_acc[p_idx][i];
                    }
                }
                __syncthreads();

                if (tid < 32) {
                    const bool has_g = (tid < n_toks) && (sh_l[tid] > 0.0f);
                    const float my_m = has_g ? sh_m[tid] : -1e30f;
                    const float my_l = has_g ? sh_l[tid] : 0.0f;
                    float m_fp = my_m;
                    #pragma unroll
                    for (int delta = 8; delta > 0; delta >>= 1) {
                        m_fp = fmaxf(m_fp, __shfl_xor_sync(0xFFFFFFFFu, m_fp, delta));
                    }
                    const float my_w = has_g ? expf(my_m - m_fp) : 0.0f;
                    float l_fp = my_l * my_w;
                    #pragma unroll
                    for (int delta = 8; delta > 0; delta >>= 1) {
                        l_fp += __shfl_xor_sync(0xFFFFFFFFu, l_fp, delta);
                    }
                    if (tid < n_toks) sh_w[tid] = my_w;

                    if (tid == 0) {
                        const float mq = sh_qm;
                        const float lq = sh_ql;
                        float m_tot = -1e30f;
                        float l_tot = 0.0f;
                        float cw_q = 0.0f;
                        float cw_fp = 0.0f;
                        if (lq > 0.0f && l_fp > 0.0f) {
                            m_tot = fmaxf(mq, m_fp);
                            cw_q = expf(mq - m_tot);
                            cw_fp = expf(m_fp - m_tot);
                            l_tot = lq * cw_q + l_fp * cw_fp;
                        } else if (lq > 0.0f) {
                            m_tot = mq;
                            cw_q = 1.0f;
                            l_tot = lq;
                        } else if (l_fp > 0.0f) {
                            m_tot = m_fp;
                            cw_fp = 1.0f;
                            l_tot = l_fp;
                        }
                        if (num_splits == 1) {
                            const float inv_l = (l_tot > 0.0f) ? (1.0f / fmaxf(l_tot, 1e-12f)) : 0.0f;
                            sh_cw_q = cw_q * inv_l;
                            sh_cw_fp = cw_fp * inv_l;
                        } else {
                            sh_cw_q = cw_q;
                            sh_cw_fp = cw_fp;
                            const int64_t slot = q_slot * num_splits + split_id;
                            partial_m[slot] = m_tot;
                            partial_l[slot] = l_tot;
                        }
                    }
                }
                __syncthreads();

                float* dst_out = (num_splits == 1)
                    ? (out_or_partial + q_slot * head_dim)
                    : (out_or_partial + (q_slot * num_splits + split_id) * head_dim);

                const float cw_q = sh_cw_q;
                const float cw_fp = sh_cw_fp;
                for (int d = tid; d < head_dim; d += KV2_KVARN_THREADS) {
                    float fp_v = 0.0f;
                    if (cw_fp != 0.0f) {
                        for (int gg = 0; gg < n_toks; ++gg) {
                            fp_v = fmaf(sh_acc[gg * padded_dim + d], sh_w[gg], fp_v);
                        }
                    }
                    dst_out[d] = fmaf(sh_qvec[d], cw_q, fp_v * cw_fp);
                }
                __syncthreads();
            }
        }
    }
}

template <int K_BITS, int V_BITS>
static void dispatch_kvarn_mq(
    dim3 grid1,
    cudaStream_t stream,
    const void* q_in,
    const uint8_t* k_packed,
    const __half* k_s_abs,
    const __half* k_z_abs,
    const __half* k_s2,
    const uint8_t* v_packed,
    const __half* v_s_abs,
    const __half* v_z_abs,
    const __half* v_s2,
    const __half* k_sink,
    const __half* v_sink,
    const __half* k_tail,
    const __half* v_tail,
    const void* seq_len_ptr,
    const void* pos_ptr,
    float* stage1_out,
    float* pm_ptr,
    float* pl_ptr,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_q,
    int head_dim,
    int padded_dim,
    int tile_size,
    int max_tiles,
    int n_sink_cap,
    int tail_cap,
    int max_seq_len,
    int k_packed_bytes,
    int v_packed_bytes,
    int bypass_quant,
    int q_dtype_code,
    int seq_is_i64,
    int pos_provided,
    int pos_is_i64,
    int num_splits,
    float scale_f) {
    if (m_q == 1) {
        kvarn_decode_attn_kernel<K_BITS, V_BITS, 1>
            <<<grid1, KV2_KVARN_THREADS, 0, stream>>>(
                q_in, k_packed, k_s_abs, k_z_abs, k_s2,
                v_packed, v_s_abs, v_z_abs, v_s2,
                k_sink, v_sink, k_tail, v_tail, seq_len_ptr, pos_ptr,
                stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_q, head_dim, padded_dim,
                tile_size, max_tiles, n_sink_cap, tail_cap, max_seq_len,
                k_packed_bytes, v_packed_bytes, bypass_quant, q_dtype_code,
                seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else if (m_q <= 2) {
        kvarn_decode_attn_kernel<K_BITS, V_BITS, 2>
            <<<grid1, KV2_KVARN_THREADS, 0, stream>>>(
                q_in, k_packed, k_s_abs, k_z_abs, k_s2,
                v_packed, v_s_abs, v_z_abs, v_s2,
                k_sink, v_sink, k_tail, v_tail, seq_len_ptr, pos_ptr,
                stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_q, head_dim, padded_dim,
                tile_size, max_tiles, n_sink_cap, tail_cap, max_seq_len,
                k_packed_bytes, v_packed_bytes, bypass_quant, q_dtype_code,
                seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else if (m_q <= 4) {
        kvarn_decode_attn_kernel<K_BITS, V_BITS, 4>
            <<<grid1, KV2_KVARN_THREADS, 0, stream>>>(
                q_in, k_packed, k_s_abs, k_z_abs, k_s2,
                v_packed, v_s_abs, v_z_abs, v_s2,
                k_sink, v_sink, k_tail, v_tail, seq_len_ptr, pos_ptr,
                stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_q, head_dim, padded_dim,
                tile_size, max_tiles, n_sink_cap, tail_cap, max_seq_len,
                k_packed_bytes, v_packed_bytes, bypass_quant, q_dtype_code,
                seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else {
        kvarn_decode_attn_kernel<K_BITS, V_BITS, 8>
            <<<grid1, KV2_KVARN_THREADS, 0, stream>>>(
                q_in, k_packed, k_s_abs, k_z_abs, k_s2,
                v_packed, v_s_abs, v_z_abs, v_s2,
                k_sink, v_sink, k_tail, v_tail, seq_len_ptr, pos_ptr,
                stage1_out, pm_ptr, pl_ptr,
                n_q_heads, n_kv_heads, gqa_ratio, m_q, head_dim, padded_dim,
                tile_size, max_tiles, n_sink_cap, tail_cap, max_seq_len,
                k_packed_bytes, v_packed_bytes, bypass_quant, q_dtype_code,
                seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_kvarn_decode_attn(
    torch::Tensor q_in,
    torch::Tensor k_packed,
    torch::Tensor k_s_abs,
    torch::Tensor k_z_abs,
    torch::Tensor k_s2,
    torch::Tensor v_packed,
    torch::Tensor v_s_abs,
    torch::Tensor v_z_abs,
    torch::Tensor v_s2,
    c10::optional<torch::Tensor> k_sink_opt,
    c10::optional<torch::Tensor> v_sink_opt,
    c10::optional<torch::Tensor> k_tail_opt,
    c10::optional<torch::Tensor> v_tail_opt,
    torch::Tensor seq_len_tensor,
    int64_t k_bits,
    int64_t v_bits,
    int64_t tile_size,
    int64_t max_seq_len,
    double attn_scale,
    bool bypass_quant = false,
    c10::optional<torch::Tensor> pos_tensor = c10::nullopt,
    c10::optional<torch::Tensor> partial_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> partial_l_opt = c10::nullopt,
    int64_t seq_len_hint = -1,
    int64_t max_splits = 32) {
    TORCH_CHECK(q_in.is_cuda(), "q_in must be CUDA");
    TORCH_CHECK(seq_len_tensor.is_cuda() && seq_len_tensor.numel() == 1,
                "seq_len_tensor must be a 1-element CUDA tensor");
    TORCH_CHECK(q_in.dim() == 3 || q_in.dim() == 4,
                "q_in must have shape [B, H_q, D] or [B, H_q, M_Q, D]");
    TORCH_CHECK((k_bits == 4 && v_bits == 2) || (k_bits == 4 && v_bits == 4) ||
                (k_bits == 2 && v_bits == 2),
                "unsupported (k_bits, v_bits); expected (4,2), (4,4), or (2,2)");

    const int64_t batch_sz = q_in.size(0);
    const int64_t n_q_heads = q_in.size(1);
    const int64_t m_q = (q_in.dim() == 4) ? q_in.size(2) : 1;
    const int64_t head_dim = (q_in.dim() == 4) ? q_in.size(3) : q_in.size(2);
    TORCH_CHECK(m_q >= 1 && m_q <= 8, "M_Q must be in [1, 8]");

    int64_t padded_dim = 64;
    while (padded_dim < head_dim) padded_dim <<= 1;
    TORCH_CHECK(padded_dim == 64 || padded_dim == 128 || padded_dim == 256,
                "padded_dim must be 64, 128, or 256");

    c10::cuda::CUDAGuard device_guard(q_in.device());
    auto q_c = q_in.contiguous();
    auto seq_c = seq_len_tensor.contiguous();
    auto out = torch::empty(q_c.sizes(), q_c.options().dtype(torch::kFloat32));

    if (batch_sz == 0 || n_q_heads == 0 || max_seq_len <= 0) {
        out.zero_();
        return out;
    }

    auto kp_c = k_packed.contiguous();
    auto ks_abs_c = k_s_abs.contiguous();
    auto kz_abs_c = k_z_abs.contiguous();
    auto ks2_c = k_s2.contiguous();
    auto vp_c = v_packed.contiguous();
    auto vs_abs_c = v_s_abs.contiguous();
    auto vz_abs_c = v_z_abs.contiguous();
    auto vs2_c = v_s2.contiguous();

    int64_t n_kv_heads = bypass_quant
        ? (k_tail_opt.has_value() && k_tail_opt.value().defined() ? k_tail_opt.value().size(1) : n_q_heads)
        : kp_c.size(1);
    const int64_t max_tiles = bypass_quant ? 0 : kp_c.size(2);
    const int64_t k_packed_bytes = bypass_quant ? 0 : kp_c.size(4);
    const int64_t v_packed_bytes = bypass_quant ? 0 : vp_c.size(4);
    TORCH_CHECK(n_kv_heads > 0 && (n_q_heads % n_kv_heads) == 0,
                "H_q must be divisible by H_kv");

    const __half* k_sink_ptr = nullptr;
    const __half* v_sink_ptr = nullptr;
    int64_t n_sink_cap = 0;
    torch::Tensor ks_c, vs_c;
    if (k_sink_opt.has_value() && k_sink_opt.value().defined() && k_sink_opt.value().numel() > 0 &&
        v_sink_opt.has_value() && v_sink_opt.value().defined() && v_sink_opt.value().numel() > 0) {
        ks_c = k_sink_opt.value().contiguous();
        vs_c = v_sink_opt.value().contiguous();
        TORCH_CHECK(ks_c.scalar_type() == torch::kFloat16 && vs_c.scalar_type() == torch::kFloat16,
                    "k_sink/v_sink must be float16");
        n_sink_cap = ks_c.size(2);
        k_sink_ptr = reinterpret_cast<const __half*>(ks_c.data_ptr<at::Half>());
        v_sink_ptr = reinterpret_cast<const __half*>(vs_c.data_ptr<at::Half>());
    }

    const __half* k_tail_ptr = nullptr;
    const __half* v_tail_ptr = nullptr;
    int64_t tail_cap = 0;
    torch::Tensor kt_c, vt_c;
    if (k_tail_opt.has_value() && k_tail_opt.value().defined() && k_tail_opt.value().numel() > 0 &&
        v_tail_opt.has_value() && v_tail_opt.value().defined() && v_tail_opt.value().numel() > 0) {
        kt_c = k_tail_opt.value().contiguous();
        vt_c = v_tail_opt.value().contiguous();
        TORCH_CHECK(kt_c.scalar_type() == torch::kFloat16 && vt_c.scalar_type() == torch::kFloat16,
                    "k_tail/v_tail must be float16");
        tail_cap = kt_c.size(2);
        k_tail_ptr = reinterpret_cast<const __half*>(kt_c.data_ptr<at::Half>());
        v_tail_ptr = reinterpret_cast<const __half*>(vt_c.data_ptr<at::Half>());
    }

    int pos_provided = 0;
    int pos_is_i64 = 1;
    const void* pos_ptr = nullptr;
    torch::Tensor pos_c;
    if (pos_tensor.has_value() && pos_tensor.value().defined() && pos_tensor.value().numel() > 0) {
        pos_c = pos_tensor.value().contiguous();
        TORCH_CHECK(pos_c.is_cuda() && pos_c.numel() == 1, "pos_tensor must be 1-element CUDA");
        pos_provided = 1;
        pos_is_i64 = (pos_c.scalar_type() == torch::kInt64) ? 1 : 0;
        pos_ptr = pos_c.data_ptr();
    }

    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);
    const int q_dtype_code = scalar_type_to_code(q_c.scalar_type());
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    int num_splits = 1;
    const int cap_splits = (max_splits < 1) ? 1 : ((max_splits > 32) ? 32 : static_cast<int>(max_splits));
    if (cap_splits > 1 && !(seq_len_hint >= 0 && seq_len_hint <= 2048)) {
        const int64_t base_blocks = batch_sz * n_kv_heads;
        num_splits = static_cast<int>((128 + base_blocks - 1) / base_blocks);
        const int64_t eff_len = (seq_len_hint > 0) ? seq_len_hint : max_seq_len;
        const int max_useful = bypass_quant
            ? static_cast<int>(eff_len < 128 ? 1 : ((eff_len + 127) / 128))
            : static_cast<int>(eff_len < tile_size ? 1 : (eff_len / tile_size));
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
        const int64_t need_out = batch_sz * n_q_heads * m_q * num_splits * head_dim;
        const int64_t need_ml = batch_sz * n_q_heads * m_q * num_splits;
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
            partial_out_buf = torch::empty({batch_sz, n_q_heads, m_q, num_splits, head_dim},
                                           q_c.options().dtype(torch::kFloat32));
            partial_m_buf = torch::empty({batch_sz, n_q_heads, m_q, num_splits},
                                         q_c.options().dtype(torch::kFloat32));
            partial_l_buf = torch::empty({batch_sz, n_q_heads, m_q, num_splits},
                                         q_c.options().dtype(torch::kFloat32));
        }
        stage1_out_ptr = partial_out_buf.data_ptr<float>();
        pm_ptr = partial_m_buf.data_ptr<float>();
        pl_ptr = partial_l_buf.data_ptr<float>();
    }

    const uint8_t* kp_ptr = bypass_quant ? nullptr : kp_c.data_ptr<uint8_t>();
    const __half* ks_abs_ptr = bypass_quant ? nullptr : reinterpret_cast<const __half*>(ks_abs_c.data_ptr<at::Half>());
    const __half* kz_abs_ptr = bypass_quant ? nullptr : reinterpret_cast<const __half*>(kz_abs_c.data_ptr<at::Half>());
    const __half* ks2_ptr = bypass_quant ? nullptr : reinterpret_cast<const __half*>(ks2_c.data_ptr<at::Half>());
    const uint8_t* vp_ptr = bypass_quant ? nullptr : vp_c.data_ptr<uint8_t>();
    const __half* vs_abs_ptr = bypass_quant ? nullptr : reinterpret_cast<const __half*>(vs_abs_c.data_ptr<at::Half>());
    const __half* vz_abs_ptr = bypass_quant ? nullptr : reinterpret_cast<const __half*>(vz_abs_c.data_ptr<at::Half>());
    const __half* vs2_ptr = bypass_quant ? nullptr : reinterpret_cast<const __half*>(vs2_c.data_ptr<at::Half>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid1(
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(num_splits),
        static_cast<unsigned int>(batch_sz));
    const float scale_f = static_cast<float>(attn_scale);

    if (k_bits == 4 && v_bits == 2) {
        dispatch_kvarn_mq<4, 2>(
            grid1, stream, q_c.data_ptr(),
            kp_ptr, ks_abs_ptr, kz_abs_ptr, ks2_ptr,
            vp_ptr, vs_abs_ptr, vz_abs_ptr, vs2_ptr,
            k_sink_ptr, v_sink_ptr, k_tail_ptr, v_tail_ptr,
            seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(head_dim), static_cast<int>(padded_dim),
            static_cast<int>(tile_size), static_cast<int>(max_tiles),
            static_cast<int>(n_sink_cap), static_cast<int>(tail_cap),
            static_cast<int>(max_seq_len), static_cast<int>(k_packed_bytes),
            static_cast<int>(v_packed_bytes), bypass_quant ? 1 : 0, q_dtype_code,
            seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else if (k_bits == 4 && v_bits == 4) {
        dispatch_kvarn_mq<4, 4>(
            grid1, stream, q_c.data_ptr(),
            kp_ptr, ks_abs_ptr, kz_abs_ptr, ks2_ptr,
            vp_ptr, vs_abs_ptr, vz_abs_ptr, vs2_ptr,
            k_sink_ptr, v_sink_ptr, k_tail_ptr, v_tail_ptr,
            seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(head_dim), static_cast<int>(padded_dim),
            static_cast<int>(tile_size), static_cast<int>(max_tiles),
            static_cast<int>(n_sink_cap), static_cast<int>(tail_cap),
            static_cast<int>(max_seq_len), static_cast<int>(k_packed_bytes),
            static_cast<int>(v_packed_bytes), bypass_quant ? 1 : 0, q_dtype_code,
            seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    } else {
        dispatch_kvarn_mq<2, 2>(
            grid1, stream, q_c.data_ptr(),
            kp_ptr, ks_abs_ptr, kz_abs_ptr, ks2_ptr,
            vp_ptr, vs_abs_ptr, vz_abs_ptr, vs2_ptr,
            k_sink_ptr, v_sink_ptr, k_tail_ptr, v_tail_ptr,
            seq_c.data_ptr(), pos_ptr, stage1_out_ptr, pm_ptr, pl_ptr,
            static_cast<int>(n_q_heads), static_cast<int>(n_kv_heads), gqa_ratio,
            static_cast<int>(m_q), static_cast<int>(head_dim), static_cast<int>(padded_dim),
            static_cast<int>(tile_size), static_cast<int>(max_tiles),
            static_cast<int>(n_sink_cap), static_cast<int>(tail_cap),
            static_cast<int>(max_seq_len), static_cast<int>(k_packed_bytes),
            static_cast<int>(v_packed_bytes), bypass_quant ? 1 : 0, q_dtype_code,
            seq_is_i64, pos_provided, pos_is_i64, num_splits, scale_f);
    }

    if (num_splits > 1) {
        const dim3 grid2(
            static_cast<unsigned int>(n_q_heads * m_q),
            static_cast<unsigned int>(batch_sz));
        const int merge_threads = (head_dim <= 64) ? 64 : ((head_dim <= 128) ? 128 : 256);
        e8_decode_attn_v2_merge_kernel<<<grid2, merge_threads, 0, stream>>>(
            stage1_out_ptr,
            pm_ptr,
            pl_ptr,
            nullptr,
            out.data_ptr<float>(),
            static_cast<int>(n_q_heads),
            gqa_ratio,
            static_cast<int>(m_q),
            num_splits,
            static_cast<int>(head_dim));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}

// ---------------------------------------------------------------------------
// 5. Gemma-4 640-row k_eq_v compact KV + dynamic per-row FP8 E4M3 (max|row|/448)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t kv2_float_to_fp8_e4m3_rn(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 31) & 1u;
    const float ax = fabsf(x);
    if (isnan(ax)) {
        return static_cast<uint8_t>((sign << 7) | 0x7Fu);
    }
    if (ax >= 448.0f) {
        return static_cast<uint8_t>((sign << 7) | 0x7Eu);
    }
    if (ax < 0.015625f) {
        // Subnormal range: smallest normal is 2^-6 = 0.015625, step is 2^-9 = 1/512.
        const int m_sub = __float2int_rn(ax * 512.0f);
        if (m_sub <= 0) {
            return static_cast<uint8_t>(sign << 7);
        }
        if (m_sub >= 8) {
            return static_cast<uint8_t>((sign << 7) | (1u << 3));
        }
        return static_cast<uint8_t>((sign << 7) | static_cast<uint32_t>(m_sub));
    }
    const uint32_t abits = bits & 0x7FFFFFFFu;
    int exp_unbiased = static_cast<int>((abits >> 23) & 0xFFu) - 127;
    int e4 = exp_unbiased + 7;
    const uint32_t mant23 = abits & 0x7FFFFFu;
    uint32_t m3 = mant23 >> 20;
    const uint32_t rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            e4 += 1;
        }
    }
    if (e4 >= 15 && m3 >= 7u) {
        e4 = 15;
        m3 = 6u;
    }
    return static_cast<uint8_t>((sign << 7) | (static_cast<uint32_t>(e4) << 3) | m3);
}

__device__ __forceinline__ float kv2_fp8_e4m3_to_float(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const int e = static_cast<int>((b >> 3) & 0xFu);
    const int m = static_cast<int>(b & 0x7u);
    float val;
    if (e == 0) {
        val = static_cast<float>(m) * (1.0f / 512.0f);
    } else if (e == 15 && m == 7) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    }
    return sign ? -val : val;
}

__global__ void gemma4_compact_fp8_pack_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    uint8_t* __restrict__ compact_buf,
    float* __restrict__ compact_scales,
    const void* __restrict__ pos_ptr,
    int n_kv_heads,
    int m_tok,
    int head_dim,
    int rot_dim,
    int max_seq_len,
    int kv_dtype_code,
    int pos_is_i64,
    int pos_is_vec) {
    const int m_idx = static_cast<int>(blockIdx.x);
    const int h_kv = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int compact_dim = head_dim + rot_dim;

    int dst_pos;
    if (pos_is_vec) {
        dst_pos = pos_is_i64
            ? static_cast<int>(reinterpret_cast<const int64_t*>(pos_ptr)[m_idx])
            : static_cast<int>(reinterpret_cast<const int32_t*>(pos_ptr)[m_idx]);
    } else {
        const int base_pos = pos_is_i64
            ? static_cast<int>(reinterpret_cast<const int64_t*>(pos_ptr)[0])
            : static_cast<int>(reinterpret_cast<const int32_t*>(pos_ptr)[0]);
        dst_pos = base_pos + m_idx;
    }
    if (dst_pos < 0 || dst_pos >= max_seq_len) {
        return;
    }

    const int64_t kv_row_off =
        ((static_cast<int64_t>(b) * n_kv_heads + h_kv) * m_tok + m_idx) * head_dim;

    float local_amax = 0.0f;
    for (int c = tid; c < compact_dim; c += blockDim.x) {
        float val;
        if (c < head_dim) {
            val = load_rms_typed(k_in, kv_row_off + c, kv_dtype_code);
        } else {
            val = load_rms_typed(v_in, kv_row_off + (c - head_dim), kv_dtype_code);
        }
        local_amax = fmaxf(local_amax, fabsf(val));
    }

    // Warp + block reduction for row_amax.
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, offset));
    }
    __shared__ float smem_amax[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        smem_amax[warp_id] = local_amax;
    }
    __syncthreads();

    float row_amax = 0.0f;
    if (tid == 0) {
        const int n_warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < n_warps; ++w) {
            row_amax = fmaxf(row_amax, smem_amax[w]);
        }
        smem_amax[0] = row_amax;
    }
    __syncthreads();
    row_amax = smem_amax[0];

    const float row_scale = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_scale = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;

    const int64_t scale_idx =
        (static_cast<int64_t>(b) * n_kv_heads + h_kv) * max_seq_len + dst_pos;
    if (tid == 0) {
        compact_scales[scale_idx] = row_scale;
    }

    uint8_t* dst_row = compact_buf + scale_idx * compact_dim;
    for (int c = tid; c < compact_dim; c += blockDim.x) {
        float val;
        if (c < head_dim) {
            val = load_rms_typed(k_in, kv_row_off + c, kv_dtype_code);
        } else {
            val = load_rms_typed(v_in, kv_row_off + (c - head_dim), kv_dtype_code);
        }
        dst_row[c] = kv2_float_to_fp8_e4m3_rn(val * inv_scale);
    }
}

void mate_cuda_gemma4_compact_fp8_pack(
    const torch::Tensor& k_in,
    const torch::Tensor& v_in,
    torch::Tensor& compact_buf,
    torch::Tensor& compact_scales,
    const torch::Tensor& pos_tensor,
    int64_t rot_dim) {
    TORCH_CHECK(k_in.is_cuda() && v_in.is_cuda(), "k_in and v_in must be CUDA tensors");
    TORCH_CHECK(compact_buf.is_cuda() && compact_scales.is_cuda(), "compact buffers must be CUDA tensors");
    TORCH_CHECK(pos_tensor.is_cuda(), "pos_tensor must be a CUDA tensor");
    TORCH_CHECK(compact_buf.is_contiguous() && compact_scales.is_contiguous(), "compact buffers must be contiguous");
    TORCH_CHECK(k_in.dim() == 4 && v_in.dim() == 4, "k_in and v_in must be 4D [B, H_kv, M, D]");
    TORCH_CHECK(k_in.sizes() == v_in.sizes(), "k_in and v_in must have identical shapes");
    TORCH_CHECK(compact_buf.scalar_type() == torch::kUInt8, "compact_buf must be uint8");
    TORCH_CHECK(compact_scales.scalar_type() == torch::kFloat32, "compact_scales must be float32");

    const auto k_c = k_in.contiguous();
    const auto v_c = v_in.contiguous();
    const auto pos_c = pos_tensor.contiguous();
    const int64_t batch_sz = k_c.size(0);
    const int64_t n_kv_heads = k_c.size(1);
    const int64_t m_tok = k_c.size(2);
    const int64_t head_dim = k_c.size(3);
    const int64_t max_seq_len = compact_buf.size(2);

    TORCH_CHECK(rot_dim > 0 && rot_dim <= head_dim, "rot_dim must be in (0, head_dim]");
    TORCH_CHECK(compact_buf.size(3) == head_dim + rot_dim, "compact_buf last dim must be head_dim + rot_dim");

    const int kv_dtype_code = scalar_type_to_code(k_c.scalar_type());
    const int pos_is_i64 = (pos_c.scalar_type() == torch::kInt64) ? 1 : 0;
    const int pos_is_vec = (pos_c.numel() == m_tok && m_tok > 1) ? 1 : 0;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(
        static_cast<unsigned int>(m_tok),
        static_cast<unsigned int>(n_kv_heads),
        static_cast<unsigned int>(batch_sz));
    const int threads = 256;
    gemma4_compact_fp8_pack_kernel<<<grid, threads, 0, stream>>>(
        k_c.data_ptr(),
        v_c.data_ptr(),
        compact_buf.data_ptr<uint8_t>(),
        compact_scales.data_ptr<float>(),
        pos_c.data_ptr(),
        static_cast<int>(n_kv_heads),
        static_cast<int>(m_tok),
        static_cast<int>(head_dim),
        static_cast<int>(rot_dim),
        static_cast<int>(max_seq_len),
        kv_dtype_code,
        pos_is_i64,
        pos_is_vec);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void gemma4_compact_fp8_decode_attn_kernel(
    const void* __restrict__ q_in,
    const uint8_t* __restrict__ compact_buf,
    const float* __restrict__ compact_scales,
    const void* __restrict__ seq_len_ptr,
    const void* __restrict__ pos_ptr,
    void* __restrict__ out_ptr,
    int n_q_heads,
    int n_kv_heads,
    int gqa_ratio,
    int m_q,
    int head_dim,
    int rot_dim,
    int max_seq_len,
    float attn_scale,
    float attn_softcap,
    int sliding_window,
    int q_dtype_code,
    int seq_is_i64,
    int pos_provided,
    int pos_is_i64,
    int pos_is_vec) {
    const int m_idx = static_cast<int>(blockIdx.x);
    const int h_q = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int h_kv = h_q / gqa_ratio;
    const int tid = static_cast<int>(threadIdx.x);
    const int compact_dim = head_dim + rot_dim;

    extern __shared__ float smem[];
    float* q_smem = smem;
    float* acc_smem = smem + head_dim;
    float* reduce_smem = acc_smem + head_dim;

    const int64_t q_row_off =
        ((static_cast<int64_t>(b) * n_q_heads + h_q) * m_q + m_idx) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_smem[d] = load_rms_typed(q_in, q_row_off + d, q_dtype_code);
        acc_smem[d] = 0.0f;
    }
    __syncthreads();

    const int total_seq = seq_is_i64
        ? static_cast<int>(reinterpret_cast<const int64_t*>(seq_len_ptr)[0])
        : static_cast<int>(reinterpret_cast<const int32_t*>(seq_len_ptr)[0]);

    int q_pos = total_seq - m_q + m_idx;
    if (pos_provided) {
        if (pos_is_vec) {
            q_pos = pos_is_i64
                ? static_cast<int>(reinterpret_cast<const int64_t*>(pos_ptr)[m_idx])
                : static_cast<int>(reinterpret_cast<const int32_t*>(pos_ptr)[m_idx]);
        } else {
            const int base_pos = pos_is_i64
                ? static_cast<int>(reinterpret_cast<const int64_t*>(pos_ptr)[0])
                : static_cast<int>(reinterpret_cast<const int32_t*>(pos_ptr)[0]);
            q_pos = base_pos + m_idx;
        }
    }

    int t_end = q_pos + 1;
    if (t_end > total_seq) {
        t_end = total_seq;
    }
    if (t_end > max_seq_len) {
        t_end = max_seq_len;
    }
    int t_start = 0;
    if (sliding_window > 0 && (q_pos - sliding_window + 1) > 0) {
        t_start = q_pos - sliding_window + 1;
    }

    const int64_t kv_base_scale = (static_cast<int64_t>(b) * n_kv_heads + h_kv) * max_seq_len;
    float m_cur = -1e30f;
    float l_cur = 0.0f;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_warps = (blockDim.x + 31) >> 5;

    for (int t = t_start; t < t_end; ++t) {
        const float row_scale = compact_scales[kv_base_scale + t];
        const uint8_t* row = compact_buf + (kv_base_scale + t) * compact_dim;

        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot = fmaf(q_smem[d], kv2_fp8_e4m3_to_float(row[d]), dot);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
        }
        if (lane_id == 0) {
            reduce_smem[warp_id] = dot;
        }
        __syncthreads();

        if (tid == 0) {
            float total_dot = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                total_dot += reduce_smem[w];
            }
            float score = total_dot * row_scale * attn_scale;
            if (attn_softcap > 0.0f) {
                score = attn_softcap * tanhf(score / attn_softcap);
            }
            const float m_new = fmaxf(m_cur, score);
            const float alpha = (l_cur > 0.0f) ? expf(m_cur - m_new) : 0.0f;
            const float p = expf(score - m_new);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
            reduce_smem[0] = alpha;
            reduce_smem[1] = p * row_scale;
        }
        __syncthreads();

        const float alpha = reduce_smem[0];
        const float p_scaled = reduce_smem[1];
        for (int d = tid; d < head_dim; d += blockDim.x) {
            const uint8_t v_byte = (d < rot_dim) ? row[head_dim + d] : row[d];
            acc_smem[d] = fmaf(p_scaled, kv2_fp8_e4m3_to_float(v_byte), acc_smem[d] * alpha);
        }
        __syncthreads();
    }

    if (tid == 0) {
        reduce_smem[0] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l = reduce_smem[0];

    for (int d = tid; d < head_dim; d += blockDim.x) {
        store_rms_typed(out_ptr, q_row_off + d, acc_smem[d] * inv_l, q_dtype_code);
    }
}

torch::Tensor mate_cuda_gemma4_compact_fp8_decode_attn(
    const torch::Tensor& q_in,
    const torch::Tensor& compact_buf,
    const torch::Tensor& compact_scales,
    const torch::Tensor& seq_len_tensor,
    int64_t rot_dim,
    double attn_scale,
    double attn_softcap,
    int64_t sliding_window,
    c10::optional<torch::Tensor> pos_tensor) {
    TORCH_CHECK(q_in.is_cuda() && compact_buf.is_cuda() && compact_scales.is_cuda(),
                "gemma4_compact_fp8_decode_attn inputs must be CUDA tensors");
    TORCH_CHECK(seq_len_tensor.is_cuda(), "seq_len_tensor must be a CUDA tensor");
    TORCH_CHECK(compact_buf.is_contiguous() && compact_scales.is_contiguous(),
                "compact buffers must be contiguous");
    TORCH_CHECK(q_in.dim() == 4, "q_in must be 4D [B, H_q, M_q, D]");
    TORCH_CHECK(compact_buf.scalar_type() == torch::kUInt8, "compact_buf must be uint8");
    TORCH_CHECK(compact_scales.scalar_type() == torch::kFloat32, "compact_scales must be float32");

    const auto q_c = q_in.contiguous();
    const auto seq_c = seq_len_tensor.contiguous();
    const int64_t batch_sz = q_c.size(0);
    const int64_t n_q_heads = q_c.size(1);
    const int64_t m_q = q_c.size(2);
    const int64_t head_dim = q_c.size(3);
    const int64_t n_kv_heads = compact_buf.size(1);
    const int64_t max_seq_len = compact_buf.size(2);
    const int gqa_ratio = static_cast<int>(n_q_heads / n_kv_heads);

    TORCH_CHECK(n_q_heads % n_kv_heads == 0, "n_q_heads must be divisible by n_kv_heads");
    TORCH_CHECK(rot_dim > 0 && rot_dim <= head_dim, "rot_dim must be in (0, head_dim]");
    TORCH_CHECK(compact_buf.size(3) == head_dim + rot_dim, "compact_buf last dim must be head_dim + rot_dim");

    auto out = torch::empty_like(q_c);
    const int q_dtype_code = scalar_type_to_code(q_c.scalar_type());
    const int seq_is_i64 = (seq_c.scalar_type() == torch::kInt64) ? 1 : 0;

    torch::Tensor pos_c;
    const void* pos_ptr = nullptr;
    int pos_provided = 0;
    int pos_is_i64 = 0;
    int pos_is_vec = 0;
    if (pos_tensor.has_value() && pos_tensor.value().defined()) {
        TORCH_CHECK(pos_tensor.value().is_cuda(), "pos_tensor must be a CUDA tensor");
        pos_c = pos_tensor.value().contiguous();
        pos_ptr = pos_c.data_ptr();
        pos_provided = 1;
        pos_is_i64 = (pos_c.scalar_type() == torch::kInt64) ? 1 : 0;
        pos_is_vec = (pos_c.numel() == m_q && m_q > 1) ? 1 : 0;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(
        static_cast<unsigned int>(m_q),
        static_cast<unsigned int>(n_q_heads),
        static_cast<unsigned int>(batch_sz));
    const int threads = 256;
    const size_t smem_bytes = static_cast<size_t>(2 * head_dim + 8) * sizeof(float);
    gemma4_compact_fp8_decode_attn_kernel<<<grid, threads, smem_bytes, stream>>>(
        q_c.data_ptr(),
        compact_buf.data_ptr<uint8_t>(),
        compact_scales.data_ptr<float>(),
        seq_c.data_ptr(),
        pos_ptr,
        out.data_ptr(),
        static_cast<int>(n_q_heads),
        static_cast<int>(n_kv_heads),
        gqa_ratio,
        static_cast<int>(m_q),
        static_cast<int>(head_dim),
        static_cast<int>(rot_dim),
        static_cast<int>(max_seq_len),
        static_cast<float>(attn_scale),
        static_cast<float>(attn_softcap),
        static_cast<int>(sliding_window),
        q_dtype_code,
        seq_is_i64,
        pos_provided,
        pos_is_i64,
        pos_is_vec);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

