"""Standalone native Mojo CLI benchmarker for MATE (Memory-Aligned Trellis Engine) kernels (zero Python dependency)."""
from std.time import perf_counter_ns
from std.math import log, sqrt
from hadamard import fwht_rows_inplace, SUBSPACE_DIM
from cptc import cptc_encode_tiles, cptc_decode_tile_f32, CPTC_HALF_LEN
from gemm import trellis_linear_forward_f32, trellis_linear_forward_i8, trellis_linear_backward_dx
from isoquant import isoquant_pack_3bit, isoquant_decode_attention


def _fill_lcg_normal(buf: Pointer[Float32, MutAnyOrigin], n: Int, seed: UInt64):
    """Box-Muller-free Irwin-Hall (sum of 12 uniforms - 6) approximate N(0, 1)."""
    var st = seed
    for i in range(n):
        var s = Float32(0.0)
        for _ in range(12):
            st = st * UInt64(6364136223846793005) + UInt64(1442695040888963407)
            var u = Float32(Int((st >> 33) & UInt64(0xFFFFFF))) / Float32(16777216.0)
            s += u
        buf.unsafe_store(i, s - Float32(6.0))


def _default_lut_f32() -> List[Float32]:
    # Exact 64-entry triangular-law N(0, 1) CPTC half-table (T[0]=-3.7392, T[63]=0.0).
    var lut: List[Float32] = [
        Float32(-3.7392), Float32(-3.3089), Float32(-3.0674), Float32(-2.8887), Float32(-2.7442), Float32(-2.6216), Float32(-2.5143), Float32(-2.4184),
        Float32(-2.3313), Float32(-2.2511), Float32(-2.1767), Float32(-2.1070), Float32(-2.0413), Float32(-1.9790), Float32(-1.9197), Float32(-1.8630),
        Float32(-1.8085), Float32(-1.7561), Float32(-1.7055), Float32(-1.6565), Float32(-1.6089), Float32(-1.5627), Float32(-1.5176), Float32(-1.4736),
        Float32(-1.4306), Float32(-1.3884), Float32(-1.3471), Float32(-1.3065), Float32(-1.2666), Float32(-1.2273), Float32(-1.1886), Float32(-1.1504),
        Float32(-1.1127), Float32(-1.0754), Float32(-1.0385), Float32(-1.0019), Float32(-0.9657), Float32(-0.9297), Float32(-0.8940), Float32(-0.8585),
        Float32(-0.8232), Float32(-0.7881), Float32(-0.7531), Float32(-0.7182), Float32(-0.6834), Float32(-0.6486), Float32(-0.6139), Float32(-0.5792),
        Float32(-0.5444), Float32(-0.5096), Float32(-0.4747), Float32(-0.4397), Float32(-0.4046), Float32(-0.3693), Float32(-0.3338), Float32(-0.2981),
        Float32(-0.2622), Float32(-0.2259), Float32(-0.1893), Float32(-0.1524), Float32(-0.1150), Float32(-0.0772), Float32(-0.0389), Float32(0.0000),
    ]
    return lut^


def main():
    var a0 = UInt16((0xD8B5 << 4) & 0xFFFF)  # L = 12
    var a1 = UInt16((0xD3BD << 4) & 0xFFFF)
    var depth = 12

    # 1. H_128 Subspace FWHT benchmark
    var fwht_rows = 1024
    var fwht_cols = 1024
    var fwht_buf = List[Float32](length=fwht_rows * fwht_cols, fill=Float32(0.0))
    _fill_lcg_normal(fwht_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), fwht_rows * fwht_cols, 11)
    var t0 = perf_counter_ns()
    var fwht_iters = 20
    for _ in range(fwht_iters):
        fwht_rows_inplace(fwht_buf.unsafe_ptr(), fwht_rows, fwht_cols, SUBSPACE_DIM)
    var t1 = perf_counter_ns()
    var fwht_ms = Float64(t1 - t0) / (Float64(fwht_iters) * 1e6)
    var fwht_gvals = (Float64(fwht_rows * fwht_cols) / 1e9) / (fwht_ms / 1e3)
    print("fwht_h128 (1024x1024):   ", fwht_ms, "ms/iter,", fwht_gvals, "Gvals/s")

    # 2. CPTC encode/decode benchmark (2, 3, 4 bpw at L=12)
    var lut = _default_lut_f32()
    var lut_i8 = List[Int8](length=CPTC_HALF_LEN, fill=Int8(0))
    var i8_scale = Float32(3.7392 / 127.0)
    for i in range(CPTC_HALF_LEN):
        var q = Int(lut[i] / i8_scale - Float32(0.5))
        if q < -127:
            q = -127
        if q > 0:
            q = 0
        lut_i8[i] = Int8(q)
    lut_i8[CPTC_HALF_LEN - 1] = Int8(0)

    var n_tiles = 64
    var tile_len = 256
    var weights = List[Float32](length=n_tiles * tile_len, fill=Float32(0.0))
    _fill_lcg_normal(weights.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n_tiles * tile_len, 42)
    var scales = List[Float32](length=n_tiles, fill=Float32(1.0))
    var decoded = List[Float32](length=n_tiles * tile_len, fill=Float32(0.0))

    for bits in range(2, 5):
        var bpt = (tile_len * bits) >> 3
        var packed = List[UInt8](length=n_tiles * bpt, fill=UInt8(0))
        var te0 = perf_counter_ns()
        cptc_encode_tiles(
            weights.unsafe_ptr(), lut.unsafe_ptr(), packed.unsafe_ptr(), scales.unsafe_ptr(),
            n_tiles, tile_len, bits, depth, a0, a1, 0,
        )
        var te1 = perf_counter_ns()

        var td0 = perf_counter_ns()
        var dec_reps = 200
        for _ in range(dec_reps):
            for ti in range(n_tiles):
                cptc_decode_tile_f32(
                    packed.unsafe_ptr().unsafe_offset(ti * bpt),
                    lut.unsafe_ptr(),
                    decoded.unsafe_ptr().unsafe_offset(ti * tile_len),
                    tile_len, bits, depth, a0, a1, scales[ti],
                )
        var td1 = perf_counter_ns()

        var mse = Float64(0.0)
        var var_w = Float64(0.0)
        for i in range(n_tiles * tile_len):
            var diff = Float64(weights[i] - decoded[i])
            mse += diff * diff
            var_w += Float64(weights[i]) * Float64(weights[i])
        mse /= Float64(n_tiles * tile_len)
        var_w /= Float64(n_tiles * tile_len)
        var eff_bits = -0.5 * log(mse / var_w) / log(Float64(2.0))
        var enc_ms = Float64(te1 - te0) / 1e6
        var dec_gvals = (Float64(n_tiles * tile_len * dec_reps) / 1e9) / (Float64(td1 - td0) / 1e9)
        print("cptc K=", bits, " L=", depth, " | enc:", enc_ms, "ms | dec:", dec_gvals, "Gvals/s | eff_bits:", eff_bits)

    # 3. Fused TrellisLinear fwd (FP32 & INT8) + Trellis-QLoRA bwd_dx benchmark
    var batch_m = 8
    var out_n = 512
    var in_k = 512
    var gemm_tiles = (out_n // 2) * (in_k // SUBSPACE_DIM)
    var bits_g = 3
    var bpt_g = (256 * bits_g) >> 3
    var w_raw = List[Float32](length=gemm_tiles * 256, fill=Float32(0.0))
    _fill_lcg_normal(w_raw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), gemm_tiles * 256, 99)
    var w_pack = List[UInt8](length=gemm_tiles * bpt_g, fill=UInt8(0))
    var w_sc = List[Float32](length=gemm_tiles, fill=Float32(1.0))
    cptc_encode_tiles(
        w_raw.unsafe_ptr(), lut.unsafe_ptr(), w_pack.unsafe_ptr(), w_sc.unsafe_ptr(),
        gemm_tiles, 256, bits_g, 10, UInt16((0xD8B5 << 6) & 0xFFFF), UInt16((0xD3BD << 6) & 0xFFFF), 0,
    )
    var x = List[Float32](length=batch_m * in_k, fill=Float32(0.1))
    var y = List[Float32](length=batch_m * out_n, fill=Float32(0.0))
    var dy = List[Float32](length=batch_m * out_n, fill=Float32(0.05))
    var dx = List[Float32](length=batch_m * in_k, fill=Float32(0.0))
    var signs = List[Int8](length=in_k, fill=Int8(1))
    var a0_10 = UInt16((0xD8B5 << 6) & 0xFFFF)
    var a1_10 = UInt16((0xD3BD << 6) & 0xFFFF)

    var reps = 25
    var tg0 = perf_counter_ns()
    for _ in range(reps):
        trellis_linear_forward_f32(
            x.unsafe_ptr(), w_pack.unsafe_ptr(), w_sc.unsafe_ptr(), lut.unsafe_ptr(),
            signs.unsafe_ptr(), y.unsafe_ptr(), batch_m, out_n, in_k, bits_g, 10, a0_10, a1_10,
        )
    var tg1 = perf_counter_ns()
    for _ in range(reps):
        trellis_linear_forward_i8(
            x.unsafe_ptr(), w_pack.unsafe_ptr(), w_sc.unsafe_ptr(), lut_i8.unsafe_ptr(),
            i8_scale, signs.unsafe_ptr(), y.unsafe_ptr(), batch_m, out_n, in_k, bits_g, 10, a0_10, a1_10,
        )
    var tg2 = perf_counter_ns()
    for _ in range(reps):
        trellis_linear_backward_dx(
            dy.unsafe_ptr(), w_pack.unsafe_ptr(), w_sc.unsafe_ptr(), lut.unsafe_ptr(),
            signs.unsafe_ptr(), dx.unsafe_ptr(), batch_m, out_n, in_k, bits_g, 10, a0_10, a1_10,
        )
    var tg3 = perf_counter_ns()
    print("trellis_gemm 8x512x512 (3b) | fwd_f32:", Float64(tg1 - tg0) / (Float64(reps) * 1e6), "ms | fwd_i8:", Float64(tg2 - tg1) / (Float64(reps) * 1e6), "ms | bwd_dx:", Float64(tg3 - tg2) / (Float64(reps) * 1e6), "ms")

    # 4. 3-bit IsoQuant compressed-space attention (seq=2048, d=128)
    var seq_len = 2048
    var dim = 128
    var kv_src = List[Float32](length=seq_len * dim, fill=Float32(0.0))
    _fill_lcg_normal(kv_src.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), seq_len * dim, 7)
    var quats = List[Float32](length=(dim // 4) * 8, fill=Float32(0.0))
    for b in range(dim // 4):
        quats[b * 8 + 0] = Float32(1.0)
        quats[b * 8 + 4] = Float32(1.0)
    # 8-level Lloyd-Max codebook for N(0, 1/128)
    var inv_sd = Float32(1.0) / sqrt(Float32(dim))
    var cb_kv: List[Float32] = [
        Float32(-2.1520) * inv_sd, Float32(-1.3439) * inv_sd, Float32(-0.7560) * inv_sd, Float32(-0.2451) * inv_sd,
        Float32(0.2451) * inv_sd, Float32(0.7560) * inv_sd, Float32(1.3439) * inv_sd, Float32(2.1520) * inv_sd,
    ]
    var k_pack = List[UInt8](length=seq_len * 48, fill=UInt8(0))
    var k_sc = List[Float32](length=seq_len, fill=Float32(1.0))
    var v_pack = List[UInt8](length=seq_len * 48, fill=UInt8(0))
    var v_sc = List[Float32](length=seq_len, fill=Float32(1.0))
    var quats_v = List[Float32](length=(dim // 4) * 8, fill=Float32(0.0))
    for b in range(dim // 4):
        quats_v[b * 8 + 0] = Float32(1.0)
        quats_v[b * 8 + 4] = Float32(1.0)
    isoquant_pack_3bit(
        kv_src.unsafe_ptr(), quats.unsafe_ptr(), cb_kv.unsafe_ptr(),
        k_pack.unsafe_ptr(), k_sc.unsafe_ptr(), seq_len, dim,
    )
    isoquant_pack_3bit(
        kv_src.unsafe_ptr(), quats_v.unsafe_ptr(), cb_kv.unsafe_ptr(),
        v_pack.unsafe_ptr(), v_sc.unsafe_ptr(), seq_len, dim,
    )
    var q_vec = List[Float32](length=dim, fill=Float32(0.1))
    var attn_out = List[Float32](length=dim, fill=Float32(0.0))
    var ta0 = perf_counter_ns()
    var attn_reps = 50
    for _ in range(attn_reps):
        isoquant_decode_attention(
            q_vec.unsafe_ptr(), k_pack.unsafe_ptr(), k_sc.unsafe_ptr(),
            v_pack.unsafe_ptr(), v_sc.unsafe_ptr(), quats.unsafe_ptr(), quats_v.unsafe_ptr(),
            cb_kv.unsafe_ptr(), attn_out.unsafe_ptr(), seq_len, dim, Float32(1.0) / sqrt(Float32(dim)),
        )
    var ta1 = perf_counter_ns()
    print("isoquant_3bit_attn (T=2048, d=128): ", Float64(ta1 - ta0) / (Float64(attn_reps) * 1e6), "ms/head (48 B/tok vs 256 B FP16)")
