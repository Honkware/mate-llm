"""3-bit IsoQuant (FWHT + paired-quaternion SO(4)) KV compression and fused attention."""
from std.memory import Pointer, bitcast
from std.math import sqrt, exp
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget
from hadamard import fwht_block_inplace


@always_inline
def _lookup_3bit_8(bits24: UInt32, cb_vec: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    """Unpack 8 3-bit indices from bits24 and gather from the 8-entry codebook in one register shuffle."""
    comptime SHIFTS_3B = SIMD[DType.uint32, 8](0, 3, 6, 9, 12, 15, 18, 21)
    comptime MASK_7 = SIMD[DType.uint32, 8](7)
    var codes = (SIMD[DType.uint32, 8](bits24) >> SHIFTS_3B) & MASK_7
    comptime if CompilationTarget.has_avx2():
        # Direct vpermps avoids the uint32->uint8->int32 Port-5 shuffle round-trip.
        return llvm_intrinsic["llvm.x86.avx2.permps", SIMD[DType.float32, 8]](
            cb_vec, codes.cast[DType.int32]()
        )
    else:
        return cb_vec._dynamic_shuffle(codes.cast[DType.uint8]())


@always_inline
def _load_bits24_tail[o: Origin](p: Pointer[UInt8, o], byte_off: Int) -> UInt32:
    var b0 = UInt32(p.unsafe_load(byte_off))
    var b1 = UInt32(p.unsafe_load(byte_off + 1))
    var b2 = UInt32(p.unsafe_load(byte_off + 2))
    return b0 | (b1 << 8) | (b2 << 16)


@always_inline
def _quat_mul_r0(p0: Float32, p1: Float32, p2: Float32, p3: Float32, q0: Float32, q1: Float32, q2: Float32, q3: Float32) -> Float32:
    return p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3


@always_inline
def _quat_mul_r1(p0: Float32, p1: Float32, p2: Float32, p3: Float32, q0: Float32, q1: Float32, q2: Float32, q3: Float32) -> Float32:
    return p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2


@always_inline
def _quat_mul_r2(p0: Float32, p1: Float32, p2: Float32, p3: Float32, q0: Float32, q1: Float32, q2: Float32, q3: Float32) -> Float32:
    return p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1


@always_inline
def _quat_mul_r3(p0: Float32, p1: Float32, p2: Float32, p3: Float32, q0: Float32, q1: Float32, q2: Float32, q3: Float32) -> Float32:
    return p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0


def _so4_blocks_inplace[m_b: MutOrigin, o_q: Origin](
    buf: Pointer[Float32, m_b],
    quats: Pointer[Float32, o_q],
    dim: Int,
    inverse: Bool,
):
    """Apply block-diagonal SO(4) rotation via quaternion double cover v -> q_L * v * conj(q_R).

    quats holds (dim / 4) * 8 floats: [qL0..3, qR0..3] per 4-vector block (unit quaternions).
    Inverse applies conj(q_L) * v * q_R.
    """
    var n_blocks = dim // 4
    for b in range(n_blocks):
        var qb = quats.unsafe_offset(b * 8)
        var l0 = qb.unsafe_load(0)
        var l1 = qb.unsafe_load(1)
        var l2 = qb.unsafe_load(2)
        var l3 = qb.unsafe_load(3)
        var r0 = qb.unsafe_load(4)
        var r1 = qb.unsafe_load(5)
        var r2 = qb.unsafe_load(6)
        var r3 = qb.unsafe_load(7)

        if not inverse:
            r1 = -r1
            r2 = -r2
            r3 = -r3
        else:
            l1 = -l1
            l2 = -l2
            l3 = -l3

        var off = b * 4
        var v0 = buf.unsafe_load(off)
        var v1 = buf.unsafe_load(off + 1)
        var v2 = buf.unsafe_load(off + 2)
        var v3 = buf.unsafe_load(off + 3)

        var t0 = _quat_mul_r0(l0, l1, l2, l3, v0, v1, v2, v3)
        var t1 = _quat_mul_r1(l0, l1, l2, l3, v0, v1, v2, v3)
        var t2 = _quat_mul_r2(l0, l1, l2, l3, v0, v1, v2, v3)
        var t3 = _quat_mul_r3(l0, l1, l2, l3, v0, v1, v2, v3)

        buf.unsafe_store(off, _quat_mul_r0(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 1, _quat_mul_r1(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 2, _quat_mul_r2(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 3, _quat_mul_r3(t0, t1, t2, t3, r0, r1, r2, r3))


def isoquant_rotate_inplace[m_b: MutOrigin, o_q: Origin](
    buf: Pointer[Float32, m_b],
    quats: Pointer[Float32, o_q],
    dim: Int,
    inverse: Bool,
):
    """Apply R = R_SO(4) o H_d (forward) or R^-1 = H_d o R_SO(4)^T (inverse)."""
    if not inverse:
        fwht_block_inplace(buf, dim)
        _so4_blocks_inplace(buf, quats, dim, False)
    else:
        _so4_blocks_inplace(buf, quats, dim, True)
        fwht_block_inplace(buf, dim)


def isoquant_pack_3bit[o_s: Origin, o_q: Origin, o_c: Origin, m_p: MutOrigin, m_sc: MutOrigin](
    src: Pointer[Float32, o_s],
    quats: Pointer[Float32, o_q],
    codebook: Pointer[Float32, o_c],
    packed_out: Pointer[UInt8, m_p],
    scales_out: Pointer[Float32, m_sc],
    n_vecs: Int,
    dim: Int,
):
    """Normalize, apply R = R_SO(4) o H_d, quantize to 8-level Lloyd-Max, pack 8 vals -> 3 bytes."""
    var bytes_per_vec = (dim * 3) // 8
    var scratch_buf = List[Float32](length=dim, fill=Float32(0.0))
    var scratch = scratch_buf.unsafe_ptr()

    for v in range(n_vecs):
        var x = src.unsafe_offset(v * dim)
        var norm_sq = Float32(0.0)
        for i in range(dim):
            var val = x.unsafe_load(i)
            norm_sq += val * val
        var norm = sqrt(norm_sq)
        scales_out.unsafe_store(v, norm)
        var inv_norm = Float32(1.0) / norm if norm > Float32(1e-8) else Float32(0.0)
        for i in range(dim):
            scratch.unsafe_store(i, x.unsafe_load(i) * inv_norm)

        isoquant_rotate_inplace(scratch, quats, dim, False)

        var dst = packed_out.unsafe_offset(v * bytes_per_vec)
        var n_groups = dim // 8
        for g in range(n_groups):
            var bits24 = 0
            for j in range(8):
                var val = scratch.unsafe_load(g * 8 + j)
                var best_k = 0
                var best_d = val - codebook.unsafe_load(0)
                if best_d < 0:
                    best_d = -best_d
                for k in range(1, 8):
                    var d = val - codebook.unsafe_load(k)
                    if d < 0:
                        d = -d
                    if d < best_d:
                        best_d = d
                        best_k = k
                bits24 |= best_k << (j * 3)
            dst.unsafe_store(g * 3, UInt8(bits24 & 0xFF))
            dst.unsafe_store(g * 3 + 1, UInt8((bits24 >> 8) & 0xFF))
            dst.unsafe_store(g * 3 + 2, UInt8((bits24 >> 16) & 0xFF))


def isoquant_decode_attention[
    o_q: Origin, o_kp: Origin, o_ks: Origin, o_vp: Origin, o_vs: Origin,
    o_qk: Origin, o_qv: Origin, o_cb: Origin, m_y: MutOrigin,
](
    q: Pointer[Float32, o_q],
    k_packed: Pointer[UInt8, o_kp],
    k_scales: Pointer[Float32, o_ks],
    v_packed: Pointer[UInt8, o_vp],
    v_scales: Pointer[Float32, o_vs],
    quats_k: Pointer[Float32, o_qk],
    quats_v: Pointer[Float32, o_qv],
    codebook: Pointer[Float32, o_cb],
    out_y: Pointer[Float32, m_y],
    seq_len: Int,
    dim: Int,
    attn_scale: Float32,
):
    """Fused compressed-space single-head decode attention directly over 3-bit packed KV.

    Never materializes FP16/FP32 K or V caches. Rotates Q once with R_K, computes
    online softmax + compressed V accumulation in R_V space, and applies R_V^-1 once.
    """
    var bytes_per_vec = (dim * 3) // 8
    var n_groups = dim // 8
    var last_g = n_groups - 1
    var cb_vec = codebook.unsafe_load[width=8](0)

    var q_rot_buf = List[Float32](length=dim, fill=Float32(0.0))
    var q_rot = q_rot_buf.unsafe_ptr()
    var ci = 0
    while ci + 8 <= dim:
        q_rot.unsafe_store[width=8](ci, q.unsafe_load[width=8](ci))
        ci += 8
    while ci < dim:
        q_rot.unsafe_store(ci, q.unsafe_load(ci))
        ci += 1
    isoquant_rotate_inplace(q_rot, quats_k, dim, False)

    var out_rot_buf = List[Float32](length=dim, fill=Float32(0.0))
    var out_rot = out_rot_buf.unsafe_ptr()

    var m_max = Float32(-1e30)
    var l_sum = Float32(0.0)

    for t in range(seq_len):
        var kp = k_packed.unsafe_offset(t * bytes_per_vec)
        var dot_a = SIMD[DType.float32, 8](0.0)
        var dot_b = SIMD[DType.float32, 8](0.0)
        # First last_g groups can read a 4-byte UInt32 safely because at least 4 bytes remain.
        var g = 0
        while g + 2 <= last_g:
            var bits_a = bitcast[DType.uint32, 1](kp.unsafe_load[width=4](g * 3))
            var bits_b = bitcast[DType.uint32, 1](kp.unsafe_load[width=4](g * 3 + 3))
            dot_a += q_rot.unsafe_load[width=8](g * 8) * _lookup_3bit_8(bits_a, cb_vec)
            dot_b += q_rot.unsafe_load[width=8](g * 8 + 8) * _lookup_3bit_8(bits_b, cb_vec)
            g += 2
        while g < last_g:
            var bits24 = bitcast[DType.uint32, 1](kp.unsafe_load[width=4](g * 3))
            dot_a += q_rot.unsafe_load[width=8](g * 8) * _lookup_3bit_8(bits24, cb_vec)
            g += 1
        var tail_k = _load_bits24_tail(kp, last_g * 3)
        dot_b += q_rot.unsafe_load[width=8](last_g * 8) * _lookup_3bit_8(tail_k, cb_vec)

        var score = (dot_a + dot_b).reduce_add() * k_scales.unsafe_load(t) * attn_scale
        var vp = v_packed.unsafe_offset(t * bytes_per_vec)
        if score > m_max:
            var alpha = exp(m_max - score)
            m_max = score
            l_sum = l_sum * alpha + Float32(1.0)
            var v_alpha = SIMD[DType.float32, 8](alpha)
            var v_vw = SIMD[DType.float32, 8](v_scales.unsafe_load(t))
            for g in range(last_g):
                var bits24 = bitcast[DType.uint32, 1](vp.unsafe_load[width=4](g * 3))
                var cb_v = _lookup_3bit_8(bits24, cb_vec)
                var base = g * 8
                var cur = out_rot.unsafe_load[width=8](base) * v_alpha
                out_rot.unsafe_store[width=8](base, cur + v_vw * cb_v)
            var tail_v = _load_bits24_tail(vp, last_g * 3)
            var last_base = last_g * 8
            var last_cur = out_rot.unsafe_load[width=8](last_base) * v_alpha
            out_rot.unsafe_store[width=8](last_base, last_cur + v_vw * _lookup_3bit_8(tail_v, cb_vec))
        else:
            var beta = exp(score - m_max)
            l_sum += beta
            var v_vw = SIMD[DType.float32, 8](beta * v_scales.unsafe_load(t))
            for g in range(last_g):
                var bits24 = bitcast[DType.uint32, 1](vp.unsafe_load[width=4](g * 3))
                var cb_v = _lookup_3bit_8(bits24, cb_vec)
                var base = g * 8
                out_rot.unsafe_store[width=8](base, out_rot.unsafe_load[width=8](base) + v_vw * cb_v)
            var tail_v = _load_bits24_tail(vp, last_g * 3)
            var last_base = last_g * 8
            out_rot.unsafe_store[width=8](
                last_base,
                out_rot.unsafe_load[width=8](last_base) + v_vw * _lookup_3bit_8(tail_v, cb_vec),
            )

    var inv_l = Float32(1.0) / l_sum if l_sum > Float32(0.0) else Float32(0.0)
    var v_inv_l = SIMD[DType.float32, 8](inv_l)
    ci = 0
    while ci + 8 <= dim:
        out_rot.unsafe_store[width=8](ci, out_rot.unsafe_load[width=8](ci) * v_inv_l)
        ci += 8
    while ci < dim:
        out_rot.unsafe_store(ci, out_rot.unsafe_load(ci) * inv_l)
        ci += 1

    isoquant_rotate_inplace(out_rot, quats_v, dim, True)
    ci = 0
    while ci + 8 <= dim:
        out_y.unsafe_store[width=8](ci, out_rot.unsafe_load[width=8](ci))
        ci += 8
    while ci < dim:
        out_y.unsafe_store(ci, out_rot.unsafe_load(ci))
        ci += 1
