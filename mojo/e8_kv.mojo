"""8D E8 nested-lattice KV cache decode and fused rotated-space attention (pure Mojo 1.2)."""
from std.bit import pop_count
from std.math import exp, round
from std.memory import Pointer, bitcast
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget


@always_inline
def _load_u24[o: Origin](p: Pointer[UInt8, o], off: Int) -> UInt32:
    var b0 = UInt32(p.unsafe_load(off))
    var b1 = UInt32(p.unsafe_load(off + 1))
    var b2 = UInt32(p.unsafe_load(off + 2))
    return b0 | (b1 << 8) | (b2 << 16)


@always_inline
def _load_u32[o: Origin](p: Pointer[UInt8, o], off: Int) -> UInt32:
    var b0 = UInt32(p.unsafe_load(off))
    var b1 = UInt32(p.unsafe_load(off + 1))
    var b2 = UInt32(p.unsafe_load(off + 2))
    var b3 = UInt32(p.unsafe_load(off + 3))
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


@always_inline
def e8_bytes_per_vec(n_blocks: Int, bits_per_block: Int) -> Int:
    """Return packed byte stride per rotated vector for the given E8 rate layout."""
    if bits_per_block == 24:
        return n_blocks * 3
    if bits_per_block == 32:
        return n_blocks * 4
    var n_beta_groups = (n_blocks + 7) >> 3
    return n_blocks * 3 + n_beta_groups * 3


@always_inline
def _fast_max8(v: SIMD[DType.float32, 8]) -> Float32:
    """NaN-free 8-lane horizontal maximum (compiles to pure vmaxps without vcmpunordps)."""
    var lo4 = v.slice[4, offset=0]()
    var hi4 = v.slice[4, offset=4]()
    var m4 = lo4.gt(hi4).select(lo4, hi4)
    var lo2 = m4.slice[2, offset=0]()
    var hi2 = m4.slice[2, offset=2]()
    var m2 = lo2.gt(hi2).select(lo2, hi2)
    return m2[0] if m2[0] > m2[1] else m2[1]


@always_inline
def q_d8(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    """Exact branchless Conway & Sloane nearest-point decoder for the 8D D8 lattice.

    Matches torch.round (round-half-to-even), first-index argmax tie-breaking,
    and >= 0.0 sign step in loom/e8_kv.py with zero branches or stack spills.
    """
    comptime BIT_MASKS = SIMD[DType.int32, 8](1, 2, 4, 8, 16, 32, 64, 128)
    comptime ZERO_I32 = SIMD[DType.int32, 8](0)
    comptime NEG_ONE_I32 = SIMD[DType.int32, 8](-1)
    comptime ZERO_F32 = SIMD[DType.float32, 8](0.0)
    comptime ONE_F32 = SIMD[DType.float32, 8](1.0)
    comptime NEG_ONE_F32 = SIMD[DType.float32, 8](-1.0)

    var z = round(x)
    var z_i = z.cast[DType.int32]()
    var parity: Int32
    var diff = x - z
    var adiff = abs(diff)
    var max_v = _fast_max8(adiff)
    var eq_mask = adiff.eq(SIMD[DType.float32, 8](max_v))
    var mask_bits: Int32

    comptime if CompilationTarget.has_avx2():
        var odd_bits = llvm_intrinsic["llvm.x86.avx.movmsk.ps.256", Int32](
            bitcast[DType.float32, 8](z_i << Int32(31))
        )
        parity = pop_count(odd_bits) & Int32(1)
        var eq_f = bitcast[DType.float32, 8](eq_mask.select(NEG_ONE_I32, ZERO_I32))
        mask_bits = llvm_intrinsic["llvm.x86.avx.movmsk.ps.256", Int32](eq_f)
    else:
        parity = z_i.reduce_add() & Int32(1)
        mask_bits = eq_mask.select(BIT_MASKS, ZERO_I32).reduce_add()

    var lowest_bit = mask_bits & (-mask_bits)
    var is_best = BIT_MASKS.eq(SIMD[DType.int32, 8](lowest_bit))
    var step_vec = diff.ge(ZERO_F32).select(ONE_F32, NEG_ONE_F32)
    var apply_mask = is_best & SIMD[DType.bool, 8](fill=(parity != Int32(0)))
    return apply_mask.select(z + step_vec, z)


@always_inline
def q_e8(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    """Exact Conway & Sloane nearest-point decoder for E8 = D8 U (D8 + 1/2)."""
    comptime HALF = SIMD[DType.float32, 8](0.5)
    var p0 = q_d8(x)
    var p1 = q_d8(x - HALF) + HALF
    var e0 = x - p0
    var e1 = x - p1
    var sq0 = e0 * e0
    var sq1 = e1 * e1
    # Branchless left-to-right sum matches PyTorch .sum(dim=-1) on exact E8 Voronoi ties.
    var d0 = ((((((sq0[0] + sq0[1]) + sq0[2]) + sq0[3]) + sq0[4]) + sq0[5]) + sq0[6]) + sq0[7]
    var d1 = ((((((sq1[0] + sq1[1]) + sq1[2]) + sq1[3]) + sq1[4]) + sq1[5]) + sq1[6]) + sq1[7]
    return SIMD[DType.bool, 8](fill=(d0 <= d1)).select(p0, p1)


@always_inline
def _q_e8_fast_pow2(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    """Exact Conway & Sloane E8 decoder for power-of-2 q where x = w / q is FP32-exact."""
    comptime HALF = SIMD[DType.float32, 8](0.5)
    var p0 = q_d8(x)
    var p1 = q_d8(x - HALF) + HALF
    var e0 = x - p0
    var e1 = x - p1
    var d0 = (e0 * e0).reduce_add()
    var d1 = (e1 * e1).reduce_add()
    return SIMD[DType.bool, 8](fill=(d0 <= d1)).select(p0, p1)


@always_inline
def _extract_e8_w[q_comptime: Int](code: Int32, q_runtime: Int32) -> SIMD[DType.float32, 8]:
    """Extract 8 base-q digits and multiply directly by the sparse lower-triangular E8 G matrix."""
    comptime if q_comptime == 8:
        comptime SHIFTS_3B = SIMD[DType.int32, 8](0, 3, 6, 9, 12, 15, 18, 21)
        var c_i = (SIMD[DType.int32, 8](code) >> SHIFTS_3B) & SIMD[DType.int32, 8](7)
        var c = c_i.cast[DType.float32]()
        var c0 = c[0]
        var c1 = c[1]
        var c2 = c[2]
        var c3 = c[3]
        var c4 = c[4]
        var c5 = c[5]
        var c6 = c[6]
        var h = Float32(0.5) * c[7]
        return SIMD[DType.float32, 8](
            c0 + c0 - c1 + h,
            c1 - c2 + h,
            c2 - c3 + h,
            c3 - c4 + h,
            c4 - c5 + h,
            c5 - c6 + h,
            c6 + h,
            h,
        )

    var rem = UInt32(code)
    var d0: Int32
    var d1: Int32
    var d2: Int32
    var d3: Int32
    var d4: Int32
    var d5: Int32
    var d6: Int32
    var d7: Int32

    comptime if q_comptime == 6:
        # Proven exact 3-level parallel tree for all rem in [0, 6^8):
        # 6^4=1296 (m4=13574217627, s4=44), 6^2=36 (m2=466034, s2=24), 6 (m1=43, s1=8).
        var hi4 = UInt32((UInt64(rem) * 13574217627) >> 44)
        var lo4 = rem - hi4 * 1296
        var p1 = (lo4 * 466034) >> 24
        var p0 = lo4 - p1 * 36
        var p3 = (hi4 * 466034) >> 24
        var p2 = hi4 - p3 * 36
        var pairs = SIMD[DType.int32, 4](Int32(p0), Int32(p1), Int32(p2), Int32(p3))
        var hi_d = (pairs * Int32(43)) >> Int32(8)
        var lo_d = pairs - hi_d * Int32(6)
        d0 = lo_d[0]
        d1 = hi_d[0]
        d2 = lo_d[1]
        d3 = hi_d[1]
        d4 = lo_d[2]
        d5 = hi_d[2]
        d6 = lo_d[3]
        d7 = hi_d[3]
    elif q_comptime == 12:
        # Proven exact 3-level parallel tree for all rem in [0, 12^8):
        # 12^4=20736 (m4=848388602, s4=44), 12^2=144 (m2=116509, s2=24), 12 (m1=171, s1=11).
        var hi4 = UInt32((UInt64(rem) * 848388602) >> 44)
        var lo4 = rem - hi4 * 20736
        var p1 = (lo4 * 116509) >> 24
        var p0 = lo4 - p1 * 144
        var p3 = (hi4 * 116509) >> 24
        var p2 = hi4 - p3 * 144
        var pairs = SIMD[DType.int32, 4](Int32(p0), Int32(p1), Int32(p2), Int32(p3))
        var hi_d = (pairs * Int32(171)) >> Int32(11)
        var lo_d = pairs - hi_d * Int32(12)
        d0 = lo_d[0]
        d1 = hi_d[0]
        d2 = lo_d[1]
        d3 = hi_d[1]
        d4 = lo_d[2]
        d5 = hi_d[2]
        d6 = lo_d[3]
        d7 = hi_d[3]
    else:
        var q = UInt32(q_runtime)
        var q0 = rem // q
        d0 = Int32(rem - q0 * q)
        var q1 = q0 // q
        d1 = Int32(q0 - q1 * q)
        var q2 = q1 // q
        d2 = Int32(q1 - q2 * q)
        var q3 = q2 // q
        d3 = Int32(q2 - q3 * q)
        var q4 = q3 // q
        d4 = Int32(q3 - q4 * q)
        var q5 = q4 // q
        d5 = Int32(q4 - q5 * q)
        var q6 = q5 // q
        d6 = Int32(q5 - q6 * q)
        d7 = Int32(q6 % q)

    # Compute integer differences before a single SIMD Int32->Float32 conversion (vcvtdq2ps).
    var w_int = SIMD[DType.int32, 8](
        d0 + d0 - d1,
        d1 - d2,
        d2 - d3,
        d3 - d4,
        d4 - d5,
        d5 - d6,
        d6,
        Int32(0),
    )
    var h = Float32(0.5) * Float32(d7)
    return w_int.cast[DType.float32]() + SIMD[DType.float32, 8](h)


@always_inline
def _d8_coset_residual(u: SIMD[DType.float32, 8], q_f: Float32) -> SIMD[DType.float32, 8]:
    """Exact residual u - q * Q_D8(u / q) with exact half-integer diffs."""
    comptime BIT_MASKS = SIMD[DType.int32, 8](1, 2, 4, 8, 16, 32, 64, 128)
    comptime ZERO_I32 = SIMD[DType.int32, 8](0)
    comptime ZERO_F32 = SIMD[DType.float32, 8](0.0)
    comptime ONE_F32 = SIMD[DType.float32, 8](1.0)
    comptime NEG_ONE_F32 = SIMD[DType.float32, 8](-1.0)
    var q_v = SIMD[DType.float32, 8](q_f)
    var z = round(u / q_v)
    var parity = z.cast[DType.int32]().reduce_add() & Int32(1)
    var diff = u - q_v * z
    var adiff = abs(diff)
    var lo4 = adiff.slice[4, offset=0]()
    var hi4 = adiff.slice[4, offset=4]()
    var m4 = lo4.gt(hi4).select(lo4, hi4)
    var lo2 = m4.slice[2, offset=0]()
    var hi2 = m4.slice[2, offset=2]()
    var m2 = lo2.gt(hi2).select(lo2, hi2)
    var max_v = m2[0] if m2[0] > m2[1] else m2[1]
    var eq_mask = adiff.eq(SIMD[DType.float32, 8](max_v))
    var mask_bits = eq_mask.select(BIT_MASKS, ZERO_I32).reduce_add()
    var lowest_bit = mask_bits & (-mask_bits)
    var is_best = BIT_MASKS.eq(SIMD[DType.int32, 8](lowest_bit))
    var step_vec = diff.ge(ZERO_F32).select(ONE_F32, NEG_ONE_F32)
    var apply_mask = is_best & SIMD[DType.bool, 8](fill=(parity != Int32(0)))
    var z_fix = apply_mask.select(z + step_vec, z)
    return u - q_v * z_fix


@always_inline
def decode_e8_block_simd[q_comptime: Int = 0](
    code: Int32,
    scale: Float32,
    q_runtime: Int32 = 0,
) -> SIMD[DType.float32, 8]:
    """Decode one E8 coset index into 8 FP32 coordinates scaled by scale (beta * rms) in registers."""
    var w = _extract_e8_w[q_comptime](code, q_runtime)
    var q_f: Float32
    comptime if q_comptime > 0:
        q_f = Float32(q_comptime)
    else:
        q_f = Float32(q_runtime)

    var v_hat: SIMD[DType.float32, 8]
    comptime if q_comptime == 8:
        var q_pt = _q_e8_fast_pow2(w * SIMD[DType.float32, 8](Float32(0.125)))
        v_hat = w - SIMD[DType.float32, 8](Float32(8.0)) * q_pt
    else:
        var r0 = _d8_coset_residual(w, q_f)
        var r1 = _d8_coset_residual(w - SIMD[DType.float32, 8](Float32(0.5) * q_f), q_f)
        var d0 = (r0 * r0).reduce_add()
        var d1 = (r1 * r1).reduce_add()
        v_hat = SIMD[DType.bool, 8](fill=(d0 <= d1)).select(r0, r1)
    return v_hat * SIMD[DType.float32, 8](scale)


@always_inline
def decode_e8_block[m: MutOrigin](
    code: Int32,
    beta: Float32,
    q: Int32,
    out_vals: Pointer[Float32, m],
    rms: Float32 = Float32(1.0),
):
    """Decode one E8 coset index and store 8 FP32 values scaled by beta * rms."""
    out_vals.unsafe_store[width=8](0, decode_e8_block_simd[0](code, beta * rms, q))


@always_inline
def unpack_e8_block[bits_per_block: Int, o: Origin](
    row: Pointer[UInt8, o],
    block_idx: Int,
    n_blocks: Int,
) -> Tuple[Int32, Int]:
    """Unpack (coset_code, beta_idx) for a single 8D block from a packed token row."""
    comptime if bits_per_block == 24:
        var word = _load_u24(row, block_idx * 3)
        return (Int32(word & 0x1FFFFF), Int((word >> 21) & 0x7))
    elif bits_per_block == 32:
        var word = _load_u32(row, block_idx * 4)
        return (Int32(word & 0x1FFFFFFF), Int((word >> 29) & 0x7))
    else:
        var code = Int32(_load_u24(row, block_idx * 3))
        var grp = block_idx >> 3
        var lane = block_idx & 7
        var b24 = _load_u24(row, n_blocks * 3 + grp * 3)
        var b_idx = Int((b24 >> UInt32(lane * 3)) & 0x7)
        return (code, b_idx)


def _e8_decode_attn_specialized[
    bits_per_block: Int,
    q_comptime: Int,
    o_q: Origin,
    o_kp: Origin,
    o_kr: Origin,
    o_vp: Origin,
    o_vr: Origin,
    o_b: Origin,
    m_o: MutOrigin,
](
    q_rot: Pointer[Float32, o_q],
    k_packed: Pointer[UInt8, o_kp],
    k_rms: Pointer[Float32, o_kr],
    v_packed: Pointer[UInt8, o_vp],
    v_rms: Pointer[Float32, o_vr],
    betas: Pointer[Float32, o_b],
    out_rot: Pointer[Float32, m_o],
    seq_len: Int,
    padded_dim: Int,
    q_mod: Int,
    attn_scale: Float32,
):
    var n_blocks = padded_dim >> 3
    var bytes_per_vec = e8_bytes_per_vec(n_blocks, bits_per_block)
    var q_i32 = Int32(q_mod)

    for b in range(n_blocks):
        out_rot.unsafe_store[width=8](b * 8, SIMD[DType.float32, 8](0.0))

    var m_max = Float32(-1e30)
    var l_sum = Float32(0.0)

    for t in range(seq_len):
        var kp = k_packed.unsafe_offset(t * bytes_per_vec)
        var dot_vec = SIMD[DType.float32, 8](0.0)

        comptime if bits_per_block == 27:
            var b_base = n_blocks * 3
            var b = 0
            while b < n_blocks:
                var b24 = _load_u24(kp, b_base + (b >> 3) * 3)
                var end_b = b + 8 if (b + 8 < n_blocks) else n_blocks
                var shift = UInt32(0)
                while b < end_b:
                    var code_k = Int32(_load_u24(kp, b * 3))
                    var b_idx = Int((b24 >> shift) & 0x7)
                    var k_vec = decode_e8_block_simd[q_comptime](
                        code_k, betas.unsafe_load(b_idx), q_i32
                    )
                    dot_vec += q_rot.unsafe_load[width=8](b * 8) * k_vec
                    shift += 3
                    b += 1
        else:
            for b in range(n_blocks):
                var kb = unpack_e8_block[bits_per_block](kp, b, n_blocks)
                var k_vec = decode_e8_block_simd[q_comptime](
                    kb[0], betas.unsafe_load(kb[1]), q_i32
                )
                dot_vec += q_rot.unsafe_load[width=8](b * 8) * k_vec

        var score = dot_vec.reduce_add() * k_rms.unsafe_load(t) * attn_scale
        var vp = v_packed.unsafe_offset(t * bytes_per_vec)
        var vr = v_rms.unsafe_load(t)

        if t == 0 or score > m_max:
            var alpha = Float32(0.0) if t == 0 else exp(m_max - score)
            m_max = score
            l_sum = l_sum * alpha + Float32(1.0)
            var v_alpha = SIMD[DType.float32, 8](alpha)

            comptime if bits_per_block == 27:
                var b_base = n_blocks * 3
                var b = 0
                while b < n_blocks:
                    var b24 = _load_u24(vp, b_base + (b >> 3) * 3)
                    var end_b = b + 8 if (b + 8 < n_blocks) else n_blocks
                    var shift = UInt32(0)
                    while b < end_b:
                        var code_v = Int32(_load_u24(vp, b * 3))
                        var b_idx = Int((b24 >> shift) & 0x7)
                        var v_vec = decode_e8_block_simd[q_comptime](
                            code_v, betas.unsafe_load(b_idx) * vr, q_i32
                        )
                        var base = b * 8
                        out_rot.unsafe_store[width=8](
                            base, out_rot.unsafe_load[width=8](base) * v_alpha + v_vec
                        )
                        shift += 3
                        b += 1
            else:
                for b in range(n_blocks):
                    var vb = unpack_e8_block[bits_per_block](vp, b, n_blocks)
                    var v_vec = decode_e8_block_simd[q_comptime](
                        vb[0], betas.unsafe_load(vb[1]) * vr, q_i32
                    )
                    var base = b * 8
                    out_rot.unsafe_store[width=8](
                        base, out_rot.unsafe_load[width=8](base) * v_alpha + v_vec
                    )
        else:
            var w_exp = exp(score - m_max)
            l_sum += w_exp
            var v_scale = w_exp * vr

            comptime if bits_per_block == 27:
                var b_base = n_blocks * 3
                var b = 0
                while b < n_blocks:
                    var b24 = _load_u24(vp, b_base + (b >> 3) * 3)
                    var end_b = b + 8 if (b + 8 < n_blocks) else n_blocks
                    var shift = UInt32(0)
                    while b < end_b:
                        var code_v = Int32(_load_u24(vp, b * 3))
                        var b_idx = Int((b24 >> shift) & 0x7)
                        var v_vec = decode_e8_block_simd[q_comptime](
                            code_v, betas.unsafe_load(b_idx) * v_scale, q_i32
                        )
                        var base = b * 8
                        out_rot.unsafe_store[width=8](
                            base, out_rot.unsafe_load[width=8](base) + v_vec
                        )
                        shift += 3
                        b += 1
            else:
                for b in range(n_blocks):
                    var vb = unpack_e8_block[bits_per_block](vp, b, n_blocks)
                    var v_vec = decode_e8_block_simd[q_comptime](
                        vb[0], betas.unsafe_load(vb[1]) * v_scale, q_i32
                    )
                    var base = b * 8
                    out_rot.unsafe_store[width=8](
                        base, out_rot.unsafe_load[width=8](base) + v_vec
                    )

    var denom = l_sum if l_sum > Float32(1e-12) else Float32(1e-12)
    var inv_l = SIMD[DType.float32, 8](Float32(1.0) / denom)
    for b in range(n_blocks):
        var base = b * 8
        out_rot.unsafe_store[width=8](base, out_rot.unsafe_load[width=8](base) * inv_l)


def e8_decode_attention_f32[
    o_q: Origin,
    o_kp: Origin,
    o_kr: Origin,
    o_vp: Origin,
    o_vr: Origin,
    o_b: Origin,
    m_o: MutOrigin,
](
    q_rot: Pointer[Float32, o_q],
    k_packed: Pointer[UInt8, o_kp],
    k_rms: Pointer[Float32, o_kr],
    v_packed: Pointer[UInt8, o_vp],
    v_rms: Pointer[Float32, o_vr],
    betas: Pointer[Float32, o_b],
    out_rot: Pointer[Float32, m_o],
    seq_len: Int,
    padded_dim: Int,
    q_mod: Int,
    bits_per_block: Int,
    attn_scale: Float32,
):
    """Fused online-softmax rotated-space decode attention directly from bit-packed E8 KV bytes."""
    if padded_dim <= 0:
        return
    if seq_len <= 0:
        for i in range(padded_dim):
            out_rot.unsafe_store(i, Float32(0.0))
        return

    if bits_per_block == 24 and q_mod == 6:
        _e8_decode_attn_specialized[24, 6](
            q_rot, k_packed, k_rms, v_packed, v_rms, betas, out_rot, seq_len, padded_dim, q_mod, attn_scale
        )
    elif bits_per_block == 27 and q_mod == 8:
        _e8_decode_attn_specialized[27, 8](
            q_rot, k_packed, k_rms, v_packed, v_rms, betas, out_rot, seq_len, padded_dim, q_mod, attn_scale
        )
    elif bits_per_block == 32 and q_mod == 12:
        _e8_decode_attn_specialized[32, 12](
            q_rot, k_packed, k_rms, v_packed, v_rms, betas, out_rot, seq_len, padded_dim, q_mod, attn_scale
        )
    elif bits_per_block == 24:
        _e8_decode_attn_specialized[24, 0](
            q_rot, k_packed, k_rms, v_packed, v_rms, betas, out_rot, seq_len, padded_dim, q_mod, attn_scale
        )
    elif bits_per_block == 32:
        _e8_decode_attn_specialized[32, 0](
            q_rot, k_packed, k_rms, v_packed, v_rms, betas, out_rot, seq_len, padded_dim, q_mod, attn_scale
        )
    else:
        _e8_decode_attn_specialized[27, 0](
            q_rot, k_packed, k_rms, v_packed, v_rms, betas, out_rot, seq_len, padded_dim, q_mod, attn_scale
        )


@export("loom_e8_decode_attn_f32")
def loom_e8_decode_attn_f32(
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    out_rot: Pointer[Float32, MutAnyOrigin],
    seq_len: Int,
    padded_dim: Int,
    q_mod: Int,
    bits_per_block: Int,
    attn_scale: Float32,
) abi("C"):
    e8_decode_attention_f32(
        q_rot, k_packed, k_rms, v_packed, v_rms, betas, out_rot,
        seq_len, padded_dim, q_mod, bits_per_block, attn_scale,
    )


@export("loom_e8_decode_block_f32")
def loom_e8_decode_block_f32(
    code: Int32,
    beta: Float32,
    rms: Float32,
    q_mod: Int,
    out_vals: Pointer[Float32, MutAnyOrigin],
) abi("C"):
    decode_e8_block(code, beta, Int32(q_mod), out_vals, rms)
