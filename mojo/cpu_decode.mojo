"""SIMD CPU decode kernels: R4KV 4-bit multi-token attention, SuffixSpeculator, RMSNorm, argmax."""
from std.math import exp, sqrt
from std.memory import Allocation, Layout, Pointer, alloc, dealloc, stack_allocation
from hadamard import fwht_block_inplace
from runtime import (
    ALIGN_64,
    CpuThreadPool,
    ParallelRangeTask,
    _next_pow2_min64,
    _quantize_block_i16_xsum,
)


comptime SUFFIX_SENTINEL = Int32(-1)
comptime _R4_MAX_DIM = 256
comptime _R4_MAX_HALF = 128
comptime _R4_MAX_SLOTS = 16


@always_inline
def _deinterleave_vec[o_src: Origin, m_e: MutOrigin, m_o: MutOrigin](
    src: Pointer[Float32, o_src],
    dst_even: Pointer[Float32, m_e],
    dst_odd: Pointer[Float32, m_o],
    dim: Int,
):
    var half = dim >> 1
    var i = 0
    while i + 4 <= half:
        var s = i << 1
        var v = src.unsafe_load[width=8](s)
        dst_even.unsafe_store[width=4](i, SIMD[DType.float32, 4](v[0], v[2], v[4], v[6]))
        dst_odd.unsafe_store[width=4](i, SIMD[DType.float32, 4](v[1], v[3], v[5], v[7]))
        i += 4
    while i < half:
        var s = i << 1
        dst_even.unsafe_store(i, src.unsafe_load(s))
        dst_odd.unsafe_store(i, src.unsafe_load(s + 1))
        i += 1


@always_inline
def _interleave_scale_vec[o_e: Origin, o_o: Origin, m_dst: MutOrigin](
    src_even: Pointer[Float32, o_e],
    src_odd: Pointer[Float32, o_o],
    dst: Pointer[Float32, m_dst],
    dim: Int,
    scale: Float32,
):
    var half = dim >> 1
    var vs = SIMD[DType.float32, 4](scale)
    var i = 0
    while i + 4 <= half:
        var ev = src_even.unsafe_load[width=4](i) * vs
        var od = src_odd.unsafe_load[width=4](i) * vs
        var out8 = SIMD[DType.float32, 8](
            ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]
        )
        dst.unsafe_store[width=8](i << 1, out8)
        i += 4
    while i < half:
        var s = i << 1
        dst.unsafe_store(s, src_even.unsafe_load(i) * scale)
        dst.unsafe_store(s + 1, src_odd.unsafe_load(i) * scale)
        i += 1


@always_inline
def _unpack_r4_4b_split[scale_dtype: DType, o_p: Origin, o_s: Origin, m_e: MutOrigin, m_o: MutOrigin](
    packed: Pointer[UInt8, o_p],
    scales: Pointer[Scalar[scale_dtype], o_s],
    out_even: Pointer[Float32, m_e],
    out_odd: Pointer[Float32, m_o],
    n_groups: Int,
):
    """Unpack group-32 4-bit R4KV nibbles directly into even/odd FP32 arrays without shuffles."""
    comptime MASK_LO = SIMD[DType.uint8, 8](0x0F)
    comptime SHIFT_HI = SIMD[DType.uint8, 8](4)
    comptime BIAS_8 = SIMD[DType.int32, 8](8)

    for g in range(n_groups):
        var sc = SIMD[DType.float32, 8](scales.unsafe_load(g).cast[DType.float32]())
        var p_off = g << 4
        var h_off = g << 4

        var b0 = packed.unsafe_load[width=8](p_off)
        var e0 = ((b0 & MASK_LO).cast[DType.int32]() - BIAS_8).cast[DType.float32]() * sc
        var o0 = ((b0 >> SHIFT_HI).cast[DType.int32]() - BIAS_8).cast[DType.float32]() * sc
        out_even.unsafe_store[width=8](h_off, e0)
        out_odd.unsafe_store[width=8](h_off, o0)

        var b1 = packed.unsafe_load[width=8](p_off + 8)
        var e1 = ((b1 & MASK_LO).cast[DType.int32]() - BIAS_8).cast[DType.float32]() * sc
        var o1 = ((b1 >> SHIFT_HI).cast[DType.int32]() - BIAS_8).cast[DType.float32]() * sc
        out_even.unsafe_store[width=8](h_off + 8, e1)
        out_odd.unsafe_store[width=8](h_off + 8, o1)


@always_inline
def _dot_split_simd[o_qe: Origin, o_qo: Origin, o_ke: Origin, o_ko: Origin](
    q_even: Pointer[Float32, o_qe],
    q_odd: Pointer[Float32, o_qo],
    k_even: Pointer[Float32, o_ke],
    k_odd: Pointer[Float32, o_ko],
    half: Int,
) -> Float32:
    var a0 = SIMD[DType.float32, 8](0.0)
    var a1 = SIMD[DType.float32, 8](0.0)
    var a2 = SIMD[DType.float32, 8](0.0)
    var a3 = SIMD[DType.float32, 8](0.0)
    var i = 0
    while i + 16 <= half:
        a0 += q_even.unsafe_load[width=8](i) * k_even.unsafe_load[width=8](i)
        a1 += q_odd.unsafe_load[width=8](i) * k_odd.unsafe_load[width=8](i)
        a2 += q_even.unsafe_load[width=8](i + 8) * k_even.unsafe_load[width=8](i + 8)
        a3 += q_odd.unsafe_load[width=8](i + 8) * k_odd.unsafe_load[width=8](i + 8)
        i += 16
    while i + 8 <= half:
        a0 += q_even.unsafe_load[width=8](i) * k_even.unsafe_load[width=8](i)
        a1 += q_odd.unsafe_load[width=8](i) * k_odd.unsafe_load[width=8](i)
        i += 8
    return ((a0 + a1) + (a2 + a3)).reduce_add()


@always_inline
def _axpy_split_rescale[m_ae: MutOrigin, m_ao: MutOrigin, o_ve: Origin, o_vo: Origin](
    acc_even: Pointer[Float32, m_ae],
    acc_odd: Pointer[Float32, m_ao],
    v_even: Pointer[Float32, o_ve],
    v_odd: Pointer[Float32, o_vo],
    alpha: Float32,
    half: Int,
):
    var va = SIMD[DType.float32, 8](alpha)
    var i = 0
    while i + 8 <= half:
        acc_even.unsafe_store[width=8](
            i, acc_even.unsafe_load[width=8](i) * va + v_even.unsafe_load[width=8](i)
        )
        acc_odd.unsafe_store[width=8](
            i, acc_odd.unsafe_load[width=8](i) * va + v_odd.unsafe_load[width=8](i)
        )
        i += 8


@always_inline
def _axpy_split_add[m_ae: MutOrigin, m_ao: MutOrigin, o_ve: Origin, o_vo: Origin](
    acc_even: Pointer[Float32, m_ae],
    acc_odd: Pointer[Float32, m_ao],
    v_even: Pointer[Float32, o_ve],
    v_odd: Pointer[Float32, o_vo],
    w: Float32,
    half: Int,
):
    var vw = SIMD[DType.float32, 8](w)
    var i = 0
    while i + 8 <= half:
        acc_even.unsafe_store[width=8](
            i, acc_even.unsafe_load[width=8](i) + v_even.unsafe_load[width=8](i) * vw
        )
        acc_odd.unsafe_store[width=8](
            i, acc_odd.unsafe_load[width=8](i) + v_odd.unsafe_load[width=8](i) * vw
        )
        i += 8


def _r4kv_attn_kv_range[
    scale_dtype: DType,
    o_q: ImmOrigin,
    o_kp: ImmOrigin,
    o_ks: ImmOrigin,
    o_vp: ImmOrigin,
    o_vs: ImmOrigin,
    m_of: MutOrigin,
    m_oq: MutOrigin,
    m_os: MutOrigin,
    m_osm: MutOrigin,
    o_sg: ImmOrigin,
](
    q_in: Pointer[Float32, o_q],
    k_packed: Pointer[UInt8, o_kp],
    k_scales: Pointer[Scalar[scale_dtype], o_ks],
    v_packed: Pointer[UInt8, o_vp],
    v_scales: Pointer[Scalar[scale_dtype], o_vs],
    out_f32: Pointer[Float32, m_of],
    out_i16: Pointer[Int16, m_oq],
    out_scales: Pointer[Float32, m_os],
    out_sum: Pointer[Int32, m_osm],
    o_signs: Pointer[Int8, o_sg],
    kvh_start: Int,
    kvh_end: Int,
    n_q_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    padded_dim: Int,
    seq_len: Int,
    max_seq_len: Int,
    m_tokens: Int,
    attn_scale: Float32,
    q_is_rotated: Bool,
    skip_o_fwht: Bool,
    quantize_out: Bool,
    has_o_signs: Bool,
    o_subspace_dim: Int,
):
    var gqa_ratio = n_q_heads // n_kv_heads
    var half = padded_dim >> 1
    var n_groups = padded_dim >> 5
    var bpt = padded_dim >> 1
    var start_pos = seq_len - m_tokens
    var max_slots = _R4_MAX_SLOTS if padded_dim <= 128 else 8
    var g_tile_cap = max_slots // m_tokens
    if g_tile_cap < 1:
        g_tile_cap = 1

    var eff_sub = o_subspace_dim if o_subspace_dim <= padded_dim else padded_dim
    var groups_per_head = padded_dim // eff_sub

    # Stack scratch (L1-resident, zero heap allocation).
    var q_even = stack_allocation[_R4_MAX_SLOTS * _R4_MAX_HALF, Float32]()
    var q_odd = stack_allocation[_R4_MAX_SLOTS * _R4_MAX_HALF, Float32]()
    var acc_even = stack_allocation[_R4_MAX_SLOTS * _R4_MAX_HALF, Float32]()
    var acc_odd = stack_allocation[_R4_MAX_SLOTS * _R4_MAX_HALF, Float32]()
    var m_max = stack_allocation[_R4_MAX_SLOTS, Float32]()
    var l_sum = stack_allocation[_R4_MAX_SLOTS, Float32]()
    var seen = stack_allocation[_R4_MAX_SLOTS, UInt8]()
    var k_even = stack_allocation[_R4_MAX_HALF, Float32]()
    var k_odd = stack_allocation[_R4_MAX_HALF, Float32]()
    var v_even = stack_allocation[_R4_MAX_HALF, Float32]()
    var v_odd = stack_allocation[_R4_MAX_HALF, Float32]()
    var tmp_vec = stack_allocation[_R4_MAX_DIM, Float32]()

    for kvh in range(kvh_start, kvh_end):
        var kv_head_off = kvh * max_seq_len
        var g0 = 0
        while g0 < gqa_ratio:
            var g_cnt = gqa_ratio - g0
            if g_cnt > g_tile_cap:
                g_cnt = g_tile_cap

            # Prepare deinterleaved Q vectors and zero accumulators for this tile.
            for gl in range(g_cnt):
                var qh = kvh * gqa_ratio + g0 + gl
                for mt in range(m_tokens):
                    var slot = gl * m_tokens + mt
                    var q_src = q_in.unsafe_offset((qh * m_tokens + mt) * padded_dim)
                    if q_is_rotated:
                        _deinterleave_vec(
                            q_src,
                            q_even.unsafe_offset(slot * half),
                            q_odd.unsafe_offset(slot * half),
                            padded_dim,
                        )
                    else:
                        var d = 0
                        while d + 8 <= padded_dim:
                            tmp_vec.unsafe_store[width=8](d, q_src.unsafe_load[width=8](d))
                            d += 8
                        fwht_block_inplace(tmp_vec, padded_dim)
                        _deinterleave_vec(
                            tmp_vec,
                            q_even.unsafe_offset(slot * half),
                            q_odd.unsafe_offset(slot * half),
                            padded_dim,
                        )

                    var ae = acc_even.unsafe_offset(slot * half)
                    var ao = acc_odd.unsafe_offset(slot * half)
                    var i = 0
                    while i + 8 <= half:
                        ae.unsafe_store[width=8](i, SIMD[DType.float32, 8](0.0))
                        ao.unsafe_store[width=8](i, SIMD[DType.float32, 8](0.0))
                        i += 8
                    m_max.unsafe_store(slot, Float32(-1e30))
                    l_sum.unsafe_store(slot, Float32(0.0))
                    seen.unsafe_store(slot, UInt8(0))

            # Single pass over the entire 4-bit KV cache for all M tokens and g_cnt heads.
            for t in range(seq_len):
                var slot_pos = t if t < max_seq_len else (t % max_seq_len)
                var kv_slot = kv_head_off + slot_pos

                _unpack_r4_4b_split[scale_dtype](
                    k_packed.unsafe_offset(kv_slot * bpt),
                    k_scales.unsafe_offset(kv_slot * n_groups),
                    k_even,
                    k_odd,
                    n_groups,
                )
                _unpack_r4_4b_split[scale_dtype](
                    v_packed.unsafe_offset(kv_slot * bpt),
                    v_scales.unsafe_offset(kv_slot * n_groups),
                    v_even,
                    v_odd,
                    n_groups,
                )

                var m_start = 0
                if t > start_pos:
                    m_start = t - start_pos

                for gl in range(g_cnt):
                    var slot_base = gl * m_tokens
                    for mt in range(m_start, m_tokens):
                        var slot = slot_base + mt
                        var dot = _dot_split_simd(
                            q_even.unsafe_offset(slot * half),
                            q_odd.unsafe_offset(slot * half),
                            k_even,
                            k_odd,
                            half,
                        )
                        var score = dot * attn_scale
                        var m_cur = m_max.unsafe_load(slot)
                        var l_cur = l_sum.unsafe_load(slot)
                        var is_first = seen.unsafe_load(slot) == UInt8(0)

                        if is_first or score > m_cur:
                            var alpha = Float32(0.0) if is_first else exp(m_cur - score)
                            m_max.unsafe_store(slot, score)
                            l_sum.unsafe_store(slot, l_cur * alpha + Float32(1.0))
                            seen.unsafe_store(slot, UInt8(1))
                            _axpy_split_rescale(
                                acc_even.unsafe_offset(slot * half),
                                acc_odd.unsafe_offset(slot * half),
                                v_even,
                                v_odd,
                                alpha,
                                half,
                            )
                        else:
                            var w = exp(score - m_cur)
                            l_sum.unsafe_store(slot, l_cur + w)
                            _axpy_split_add(
                                acc_even.unsafe_offset(slot * half),
                                acc_odd.unsafe_offset(slot * half),
                                v_even,
                                v_odd,
                                w,
                                half,
                            )

            # Finalize outputs (inverse FWHT unless skip_o_fwht, optional direct o_proj quant).
            for gl in range(g_cnt):
                var qh = kvh * gqa_ratio + g0 + gl
                for mt in range(m_tokens):
                    var slot = gl * m_tokens + mt
                    var l_val = l_sum.unsafe_load(slot)
                    var denom = l_val if l_val > Float32(1e-12) else Float32(1e-12)
                    var inv_l = Float32(1.0) / denom

                    _interleave_scale_vec(
                        acc_even.unsafe_offset(slot * half),
                        acc_odd.unsafe_offset(slot * half),
                        tmp_vec,
                        padded_dim,
                        inv_l,
                    )

                    if not skip_o_fwht:
                        fwht_block_inplace(tmp_vec, padded_dim)

                    if not quantize_out:
                        var dst = out_f32.unsafe_offset((mt * n_q_heads + qh) * head_dim)
                        var d = 0
                        while d + 8 <= head_dim:
                            dst.unsafe_store[width=8](d, tmp_vec.unsafe_load[width=8](d))
                            d += 8
                        while d < head_dim:
                            dst.unsafe_store(d, tmp_vec.unsafe_load(d))
                            d += 1
                    else:
                        if not skip_o_fwht:
                            if has_o_signs:
                                var sg = o_signs.unsafe_offset(qh * padded_dim)
                                var d = 0
                                while d + 8 <= padded_dim:
                                    var x = tmp_vec.unsafe_load[width=8](d)
                                    var s = sg.unsafe_load[width=8](d).cast[DType.float32]()
                                    tmp_vec.unsafe_store[width=8](d, x * s)
                                    d += 8
                            for gb in range(groups_per_head):
                                fwht_block_inplace(tmp_vec.unsafe_offset(gb * eff_sub), eff_sub)

                        var q_dst = out_i16.unsafe_offset((mt * n_q_heads + qh) * padded_dim)
                        var sc_dst = out_scales.unsafe_offset(
                            (mt * n_q_heads + qh) * groups_per_head
                        )
                        var sm_dst = out_sum.unsafe_offset(
                            (mt * n_q_heads + qh) * groups_per_head
                        )
                        for gb in range(groups_per_head):
                            var off = gb * eff_sub
                            var qres = _quantize_block_i16_xsum(
                                tmp_vec.unsafe_offset(off),
                                q_dst.unsafe_offset(off),
                                eff_sub,
                            )
                            sc_dst.unsafe_store(gb, qres[0])
                            sm_dst.unsafe_store(gb, qres[1])

            g0 += g_cnt


@fieldwise_init
struct _R4KVAttnTask[
    scale_dtype: DType,
    o_q: ImmOrigin,
    o_kp: ImmOrigin,
    o_ks: ImmOrigin,
    o_vp: ImmOrigin,
    o_vs: ImmOrigin,
    m_of: MutOrigin,
    m_oq: MutOrigin,
    m_os: MutOrigin,
    m_osm: MutOrigin,
    o_sg: ImmOrigin,
](ParallelRangeTask):
    var q_in: Pointer[Float32, Self.o_q]
    var k_packed: Pointer[UInt8, Self.o_kp]
    var k_scales: Pointer[Scalar[Self.scale_dtype], Self.o_ks]
    var v_packed: Pointer[UInt8, Self.o_vp]
    var v_scales: Pointer[Scalar[Self.scale_dtype], Self.o_vs]
    var out_f32: Pointer[Float32, Self.m_of]
    var out_i16: Pointer[Int16, Self.m_oq]
    var out_scales: Pointer[Float32, Self.m_os]
    var out_sum: Pointer[Int32, Self.m_osm]
    var o_signs: Pointer[Int8, Self.o_sg]
    var n_q_heads: Int
    var n_kv_heads: Int
    var head_dim: Int
    var padded_dim: Int
    var seq_len: Int
    var max_seq_len: Int
    var m_tokens: Int
    var attn_scale: Float32
    var q_is_rotated: Bool
    var skip_o_fwht: Bool
    var quantize_out: Bool
    var has_o_signs: Bool
    var o_subspace_dim: Int

    def run(self, start: Int, end: Int):
        _r4kv_attn_kv_range[Self.scale_dtype](
            self.q_in,
            self.k_packed,
            self.k_scales,
            self.v_packed,
            self.v_scales,
            self.out_f32,
            self.out_i16,
            self.out_scales,
            self.out_sum,
            self.o_signs,
            start,
            end,
            self.n_q_heads,
            self.n_kv_heads,
            self.head_dim,
            self.padded_dim,
            self.seq_len,
            self.max_seq_len,
            self.m_tokens,
            self.attn_scale,
            self.q_is_rotated,
            self.skip_o_fwht,
            self.quantize_out,
            self.has_o_signs,
            self.o_subspace_dim,
        )


def cpu_r4kv_decode_attn_m_pool[
    scale_dtype: DType = DType.float16,
    o_q: ImmOrigin = ImmutAnyOrigin,
    o_kp: ImmOrigin = ImmutAnyOrigin,
    o_ks: ImmOrigin = ImmutAnyOrigin,
    o_vp: ImmOrigin = ImmutAnyOrigin,
    o_vs: ImmOrigin = ImmutAnyOrigin,
    m_of: MutOrigin = MutAnyOrigin,
    m_oq: MutOrigin = MutAnyOrigin,
    m_os: MutOrigin = MutAnyOrigin,
    m_osm: MutOrigin = MutAnyOrigin,
    o_sg: ImmOrigin = ImmutAnyOrigin,
](
    q_in: Pointer[Float32, o_q],
    k_packed: Pointer[UInt8, o_kp],
    k_scales: Pointer[Scalar[scale_dtype], o_ks],
    v_packed: Pointer[UInt8, o_vp],
    v_scales: Pointer[Scalar[scale_dtype], o_vs],
    out_f32: Pointer[Float32, m_of],
    out_i16: Pointer[Int16, m_oq],
    out_scales: Pointer[Float32, m_os],
    out_sum: Pointer[Int32, m_osm],
    o_signs: Pointer[Int8, o_sg],
    n_q_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    max_seq_len: Int,
    m_tokens: Int,
    attn_scale: Float32,
    mut pool: CpuThreadPool,
    q_is_rotated: Bool = True,
    skip_o_fwht: Bool = False,
    quantize_out: Bool = False,
    has_o_signs: Bool = False,
    o_subspace_dim: Int = 128,
    num_threads: Int = 0,
):
    """Multi-token GQA 4-bit R4KV decode attention dispatched across a persistent CpuThreadPool."""
    if n_q_heads <= 0 or n_kv_heads <= 0 or head_dim <= 0 or m_tokens <= 0 or seq_len <= 0:
        return
    var padded_dim = _next_pow2_min64(head_dim)
    var task = _R4KVAttnTask[scale_dtype](
        q_in,
        k_packed,
        k_scales,
        v_packed,
        v_scales,
        out_f32,
        out_i16,
        out_scales,
        out_sum,
        o_signs,
        n_q_heads,
        n_kv_heads,
        head_dim,
        padded_dim,
        seq_len,
        max_seq_len,
        m_tokens,
        attn_scale,
        q_is_rotated,
        skip_o_fwht,
        quantize_out,
        has_o_signs,
        o_subspace_dim,
    )
    pool.dispatch_ranges(n_kv_heads, task, max_threads=num_threads, min_items=2)


def cpu_r4kv_decode_attn_m[
    scale_dtype: DType = DType.float16,
    o_q: ImmOrigin = ImmutAnyOrigin,
    o_kp: ImmOrigin = ImmutAnyOrigin,
    o_ks: ImmOrigin = ImmutAnyOrigin,
    o_vp: ImmOrigin = ImmutAnyOrigin,
    o_vs: ImmOrigin = ImmutAnyOrigin,
    m_of: MutOrigin = MutAnyOrigin,
    m_oq: MutOrigin = MutAnyOrigin,
    m_os: MutOrigin = MutAnyOrigin,
    m_osm: MutOrigin = MutAnyOrigin,
    o_sg: ImmOrigin = ImmutAnyOrigin,
](
    q_in: Pointer[Float32, o_q],
    k_packed: Pointer[UInt8, o_kp],
    k_scales: Pointer[Scalar[scale_dtype], o_ks],
    v_packed: Pointer[UInt8, o_vp],
    v_scales: Pointer[Scalar[scale_dtype], o_vs],
    out_f32: Pointer[Float32, m_of],
    out_i16: Pointer[Int16, m_oq],
    out_scales: Pointer[Float32, m_os],
    out_sum: Pointer[Int32, m_osm],
    o_signs: Pointer[Int8, o_sg],
    n_q_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    max_seq_len: Int,
    m_tokens: Int,
    attn_scale: Float32,
    q_is_rotated: Bool = True,
    skip_o_fwht: Bool = False,
    quantize_out: Bool = False,
    has_o_signs: Bool = False,
    o_subspace_dim: Int = 128,
    num_threads: Int = 1,
):
    """Multi-token (M=1..8) causal GQA 4-bit R4KV decode attention with optional Zero-FWHT."""
    if n_q_heads <= 0 or n_kv_heads <= 0 or head_dim <= 0 or m_tokens <= 0 or seq_len <= 0:
        return
    var padded_dim = _next_pow2_min64(head_dim)
    if num_threads <= 1 or n_kv_heads < 2:
        _r4kv_attn_kv_range[scale_dtype](
            q_in,
            k_packed,
            k_scales,
            v_packed,
            v_scales,
            out_f32,
            out_i16,
            out_scales,
            out_sum,
            o_signs,
            0,
            n_kv_heads,
            n_q_heads,
            n_kv_heads,
            head_dim,
            padded_dim,
            seq_len,
            max_seq_len,
            m_tokens,
            attn_scale,
            q_is_rotated,
            skip_o_fwht,
            quantize_out,
            has_o_signs,
            o_subspace_dim,
        )
        return
    var pool = CpuThreadPool(num_threads)
    cpu_r4kv_decode_attn_m_pool[scale_dtype](
        q_in,
        k_packed,
        k_scales,
        v_packed,
        v_scales,
        out_f32,
        out_i16,
        out_scales,
        out_sum,
        o_signs,
        n_q_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        max_seq_len,
        m_tokens,
        attn_scale,
        pool,
        q_is_rotated=q_is_rotated,
        skip_o_fwht=skip_o_fwht,
        quantize_out=quantize_out,
        has_o_signs=has_o_signs,
        o_subspace_dim=o_subspace_dim,
        num_threads=num_threads,
    )


@always_inline
def _suffix_hash2(a: Int32, b: Int32, mask: UInt64) -> Int:
    var h = (UInt64(UInt32(a)) * UInt64(0x9E3779B97F4A7C15)) ^ (
        UInt64(UInt32(b)) * UInt64(0xBF58476D1CE4E5B9)
    )
    h ^= h >> UInt64(30)
    return Int(h & mask)


@always_inline
def _suffix_hash1(a: Int32, mask: UInt64) -> Int:
    var h = UInt64(UInt32(a)) * UInt64(0x9E3779B97F4A7C15)
    h ^= h >> UInt64(30)
    return Int(h & mask)


struct SuffixSpeculator(Movable):
    """Zero-allocation n-gram suffix drafter for CPU speculative decoding (< 2 us on 32K history)."""

    var max_history: Int
    var table_size: Int
    var table_mask: UInt64
    var min_match_len: Int
    var max_ngram: Int
    var max_probes: Int
    var hist_len: Int
    var _key_len: Int
    var _history: Allocation[Int32, alignment=ALIGN_64]
    var _prev_pos: Allocation[Int32, alignment=ALIGN_64]
    var _head_pos: Allocation[Int32, alignment=ALIGN_64]

    def __init__(
        out self,
        max_history: Int = 65536,
        table_bits: Int = 16,
        min_match_len: Int = 2,
        max_ngram: Int = 32,
        max_probes: Int = 64,
    ):
        var cap = max_history if max_history >= 1024 else 1024
        var bits = table_bits if table_bits >= 10 else 10
        if bits > 20:
            bits = 20
        var tsz = 1 << bits

        self.max_history = cap
        self.table_size = tsz
        self.table_mask = UInt64(tsz - 1)
        self.min_match_len = min_match_len if min_match_len >= 1 else 1
        self.max_ngram = max_ngram if max_ngram >= self.min_match_len else self.min_match_len
        self.max_probes = max_probes if max_probes >= 1 else 1
        self.hist_len = 0
        self._key_len = 1 if self.min_match_len == 1 else 2

        self._history = alloc(Layout[Int32, alignment=ALIGN_64](count=cap))
        self._prev_pos = alloc(Layout[Int32, alignment=ALIGN_64](count=cap))
        self._head_pos = alloc(Layout[Int32, alignment=ALIGN_64](count=tsz))
        self.reset()

    def __deinit__(deinit self):
        dealloc(self._head_pos^)
        dealloc(self._prev_pos^)
        dealloc(self._history^)

    def reset(mut self):
        self.hist_len = 0
        var hp = self._head_pos.unsafe_ptr()
        var neg1 = SIMD[DType.int32, 8](-1)
        var i = 0
        while i + 8 <= self.table_size:
            hp.unsafe_store[width=8](i, neg1)
            i += 8
        while i < self.table_size:
            hp.unsafe_store(i, Int32(-1))
            i += 1

    def _compact_half(mut self):
        var keep = self.hist_len >> 1
        var drop = self.hist_len - keep
        var hist = self._history.unsafe_ptr()
        for i in range(keep):
            hist.unsafe_store(i, hist.unsafe_load(drop + i))
        self.reset()
        for i in range(keep):
            self._index_existing_pos(i)
        self.hist_len = keep

    @always_inline
    def _index_existing_pos(mut self, pos: Int):
        var hist = self._history.unsafe_ptr()
        var prev = self._prev_pos.unsafe_ptr()
        var head = self._head_pos.unsafe_ptr()
        var tok = hist.unsafe_load(pos)
        if tok == SUFFIX_SENTINEL:
            prev.unsafe_store(pos, Int32(-1))
            return
        if self._key_len == 1:
            var b = _suffix_hash1(tok, self.table_mask)
            prev.unsafe_store(pos, head.unsafe_load(b))
            head.unsafe_store(b, Int32(pos))
        else:
            if pos == 0:
                prev.unsafe_store(pos, Int32(-1))
                return
            var prev_tok = hist.unsafe_load(pos - 1)
            if prev_tok == SUFFIX_SENTINEL:
                prev.unsafe_store(pos, Int32(-1))
                return
            var b = _suffix_hash2(prev_tok, tok, self.table_mask)
            prev.unsafe_store(pos, head.unsafe_load(b))
            head.unsafe_store(b, Int32(pos))

    @always_inline
    def append_token(mut self, tok: Int32):
        if self.hist_len >= self.max_history:
            self._compact_half()
        var pos = self.hist_len
        self._history.unsafe_ptr().unsafe_store(pos, tok)
        self.hist_len = pos + 1
        self._index_existing_pos(pos)

    def update[o: Origin](mut self, tokens: Pointer[Int32, o], count: Int):
        for i in range(count):
            self.append_token(tokens.unsafe_load(i))

    def propose[o_c: Origin, m_d: MutOrigin](
        self,
        context: Pointer[Int32, o_c],
        ctx_len: Int,
        draft_out: Pointer[Int32, m_d],
        max_draft: Int,
    ) -> Int:
        if max_draft <= 0 or ctx_len < self.min_match_len or self.hist_len < self.min_match_len:
            return 0

        var tail_len = ctx_len if ctx_len < self.max_ngram else self.max_ngram
        var tail_base = ctx_len - tail_len
        var last_tok = context.unsafe_load(ctx_len - 1)
        if last_tok == SUFFIX_SENTINEL:
            return 0

        var bucket: Int
        var prev_tok = Int32(0)
        if self._key_len == 1:
            bucket = _suffix_hash1(last_tok, self.table_mask)
        else:
            prev_tok = context.unsafe_load(ctx_len - 2)
            if prev_tok == SUFFIX_SENTINEL:
                return 0
            bucket = _suffix_hash2(prev_tok, last_tok, self.table_mask)

        var hist = self._history.unsafe_ptr()
        var prev_links = self._prev_pos.unsafe_ptr()
        var pos = Int(self._head_pos.unsafe_ptr().unsafe_load(bucket))

        var best_len = 0
        var best_avail = 0
        var best_pos = -1
        var probes = 0

        while pos >= 0 and probes < self.max_probes:
            probes += 1
            var nxt = pos + 1
            if nxt < self.hist_len and hist.unsafe_load(nxt) != SUFFIX_SENTINEL:
                var anchor_ok = hist.unsafe_load(pos) == last_tok
                if anchor_ok and self._key_len == 2:
                    anchor_ok = pos > 0 and hist.unsafe_load(pos - 1) == prev_tok
                if anchor_ok:
                    var matched = self._key_len
                    while matched < tail_len:
                        var h_idx = pos - matched
                        if h_idx < 0:
                            break
                        var h_tok = hist.unsafe_load(h_idx)
                        if (
                            h_tok == SUFFIX_SENTINEL
                            or h_tok != context.unsafe_load(tail_base + tail_len - 1 - matched)
                        ):
                            break
                        matched += 1

                    if matched >= self.min_match_len:
                        if matched > best_len:
                            var avail = 0
                            var c_idx = pos + 1
                            while (
                                avail < max_draft
                                and c_idx < self.hist_len
                                and hist.unsafe_load(c_idx) != SUFFIX_SENTINEL
                            ):
                                avail += 1
                                c_idx += 1
                            if avail > 0:
                                best_len = matched
                                best_avail = avail
                                best_pos = pos
                                if best_len == tail_len and best_avail >= max_draft:
                                    break
                        elif matched == best_len and best_avail < max_draft:
                            var avail = 0
                            var c_idx = pos + 1
                            while (
                                avail < max_draft
                                and c_idx < self.hist_len
                                and hist.unsafe_load(c_idx) != SUFFIX_SENTINEL
                            ):
                                avail += 1
                                c_idx += 1
                            if avail > best_avail:
                                best_avail = avail
                                best_pos = pos
                                if best_len == tail_len and best_avail >= max_draft:
                                    break

            pos = Int(prev_links.unsafe_load(pos))

        if best_pos < 0 or best_avail <= 0:
            return 0
        for i in range(best_avail):
            draft_out.unsafe_store(i, hist.unsafe_load(best_pos + 1 + i))
        return best_avail

    def propose_from_history[m_d: MutOrigin](
        self,
        draft_out: Pointer[Int32, m_d],
        max_draft: Int,
    ) -> Int:
        return self.propose(self._history.unsafe_ptr(), self.hist_len, draft_out, max_draft)


def cpu_suffix_speculate_step[o_n: Origin, m_d: MutOrigin](
    mut spec: SuffixSpeculator,
    new_tokens: Pointer[Int32, o_n],
    n_new: Int,
    draft_out: Pointer[Int32, m_d],
    max_draft: Int,
) -> Int:
    """Ingest newly committed tokens and return up to max_draft suffix-matched draft tokens."""
    if n_new > 0:
        spec.update(new_tokens, n_new)
    return spec.propose_from_history(draft_out, max_draft)


def cpu_suffix_speculate_step[o_h: Origin, m_d: MutOrigin](
    history: Pointer[Int32, o_h],
    hist_len: Int,
    draft_out: Pointer[Int32, m_d],
    max_draft: Int,
    min_match_len: Int = 2,
    max_ngram: Int = 32,
) -> Int:
    """Stateless SIMD-accelerated backward suffix scan over raw history (zero allocation)."""
    if max_draft <= 0 or hist_len < min_match_len + 1:
        return 0
    var eff_min = min_match_len if min_match_len >= 1 else 1
    var tail_len = hist_len if hist_len < max_ngram else max_ngram
    var last_tok = history.unsafe_load(hist_len - 1)
    if last_tok == SUFFIX_SENTINEL:
        return 0

    var key_len = 1 if eff_min == 1 else 2
    var prev_tok = history.unsafe_load(hist_len - 2) if key_len == 2 else Int32(0)
    if key_len == 2 and prev_tok == SUFFIX_SENTINEL:
        return 0

    var best_len = 0
    var best_avail = 0
    var best_pos = -1

    var v_last = SIMD[DType.int32, 8](last_tok)
    var v_prev = SIMD[DType.int32, 8](prev_tok)

    # Scan newest-first from hist_len - 2 down to key_len - 1.
    var hi = hist_len - 2
    var lo_bound = key_len - 1

    while hi >= lo_bound:
        if hi - 7 >= lo_bound:
            var base = hi - 7
            var cur8 = history.unsafe_load[width=8](base)
            var mask = cur8.eq(v_last)
            if key_len == 2:
                var prv8 = history.unsafe_load[width=8](base - 1)
                mask = mask & prv8.eq(v_prev)
            if mask.reduce_or():
                for lane_rev in range(7, -1, -1):
                    if mask[lane_rev]:
                        var pos = base + lane_rev
                        var nxt = pos + 1
                        if nxt < hist_len and history.unsafe_load(nxt) != SUFFIX_SENTINEL:
                            var matched = key_len
                            while matched < tail_len:
                                var idx = pos - matched
                                if idx < 0:
                                    break
                                var tok = history.unsafe_load(idx)
                                if (
                                    tok == SUFFIX_SENTINEL
                                    or tok != history.unsafe_load(hist_len - 1 - matched)
                                ):
                                    break
                                matched += 1
                            if matched >= eff_min:
                                if matched > best_len:
                                    var avail = 0
                                    var c_idx = pos + 1
                                    while (
                                        avail < max_draft
                                        and c_idx < hist_len
                                        and history.unsafe_load(c_idx) != SUFFIX_SENTINEL
                                    ):
                                        avail += 1
                                        c_idx += 1
                                    if avail > 0:
                                        best_len = matched
                                        best_avail = avail
                                        best_pos = pos
                                        if best_len == tail_len and best_avail >= max_draft:
                                            hi = lo_bound - 1
                                            break
                                elif matched == best_len and best_avail < max_draft:
                                    var avail = 0
                                    var c_idx = pos + 1
                                    while (
                                        avail < max_draft
                                        and c_idx < hist_len
                                        and history.unsafe_load(c_idx) != SUFFIX_SENTINEL
                                    ):
                                        avail += 1
                                        c_idx += 1
                                    if avail > best_avail:
                                        best_avail = avail
                                        best_pos = pos
                                        if best_len == tail_len and best_avail >= max_draft:
                                            hi = lo_bound - 1
                                            break
            hi -= 8
        else:
            var pos = hi
            var ok = history.unsafe_load(pos) == last_tok
            if ok and key_len == 2:
                ok = history.unsafe_load(pos - 1) == prev_tok
            if ok and history.unsafe_load(pos + 1) != SUFFIX_SENTINEL:
                var matched = key_len
                while matched < tail_len:
                    var idx = pos - matched
                    if idx < 0:
                        break
                    var tok = history.unsafe_load(idx)
                    if (
                        tok == SUFFIX_SENTINEL
                        or tok != history.unsafe_load(hist_len - 1 - matched)
                    ):
                        break
                    matched += 1
                if matched >= eff_min:
                    if matched > best_len:
                        var avail = 0
                        var c_idx = pos + 1
                        while (
                            avail < max_draft
                            and c_idx < hist_len
                            and history.unsafe_load(c_idx) != SUFFIX_SENTINEL
                        ):
                            avail += 1
                            c_idx += 1
                        if avail > 0:
                            best_len = matched
                            best_avail = avail
                            best_pos = pos
                            if best_len == tail_len and best_avail >= max_draft:
                                break
                    elif matched == best_len and best_avail < max_draft:
                        var avail = 0
                        var c_idx = pos + 1
                        while (
                            avail < max_draft
                            and c_idx < hist_len
                            and history.unsafe_load(c_idx) != SUFFIX_SENTINEL
                        ):
                            avail += 1
                            c_idx += 1
                        if avail > best_avail:
                            best_avail = avail
                            best_pos = pos
                            if best_len == tail_len and best_avail >= max_draft:
                                break
            hi -= 1

    if best_pos < 0 or best_avail <= 0:
        return 0
    for i in range(best_avail):
        draft_out.unsafe_store(i, history.unsafe_load(best_pos + 1 + i))
    return best_avail


def cpu_rmsnorm_f32_fast[o_x: Origin, o_w: Origin, m_y: MutOrigin](
    x: Pointer[Float32, o_x],
    weight: Pointer[Float32, o_w],
    out_y: Pointer[Float32, m_y],
    rows: Int,
    cols: Int,
    eps: Float32,
    weight_offset: Float32 = Float32(0.0),
):
    """Unrolled 4-accumulator SIMD RMSNorm supporting optional Gemma weight_offset."""
    if rows <= 0 or cols <= 0:
        return
    var inv_cols = Float32(1.0) / Float32(cols)
    var v_woff = SIMD[DType.float32, 8](weight_offset)

    for r in range(rows):
        var xr = x.unsafe_offset(r * cols)
        var yr = out_y.unsafe_offset(r * cols)

        var a0 = SIMD[DType.float32, 8](0.0)
        var a1 = SIMD[DType.float32, 8](0.0)
        var a2 = SIMD[DType.float32, 8](0.0)
        var a3 = SIMD[DType.float32, 8](0.0)
        var c = 0
        while c + 32 <= cols:
            var v0 = xr.unsafe_load[width=8](c)
            var v1 = xr.unsafe_load[width=8](c + 8)
            var v2 = xr.unsafe_load[width=8](c + 16)
            var v3 = xr.unsafe_load[width=8](c + 24)
            a0 += v0 * v0
            a1 += v1 * v1
            a2 += v2 * v2
            a3 += v3 * v3
            c += 32
        while c + 8 <= cols:
            var v = xr.unsafe_load[width=8](c)
            a0 += v * v
            c += 8
        var ss = ((a0 + a1) + (a2 + a3)).reduce_add()
        while c < cols:
            var v = xr.unsafe_load(c)
            ss += v * v
            c += 1

        var rstd = Float32(1.0) / sqrt(ss * inv_cols + eps)
        var vr = SIMD[DType.float32, 8](rstd)

        c = 0
        while c + 32 <= cols:
            yr.unsafe_store[width=8](
                c, xr.unsafe_load[width=8](c) * vr * (weight.unsafe_load[width=8](c) + v_woff)
            )
            yr.unsafe_store[width=8](
                c + 8,
                xr.unsafe_load[width=8](c + 8) * vr * (weight.unsafe_load[width=8](c + 8) + v_woff),
            )
            yr.unsafe_store[width=8](
                c + 16,
                xr.unsafe_load[width=8](c + 16)
                * vr
                * (weight.unsafe_load[width=8](c + 16) + v_woff),
            )
            yr.unsafe_store[width=8](
                c + 24,
                xr.unsafe_load[width=8](c + 24)
                * vr
                * (weight.unsafe_load[width=8](c + 24) + v_woff),
            )
            c += 32
        while c + 8 <= cols:
            yr.unsafe_store[width=8](
                c, xr.unsafe_load[width=8](c) * vr * (weight.unsafe_load[width=8](c) + v_woff)
            )
            c += 8
        while c < cols:
            yr.unsafe_store(
                c, xr.unsafe_load(c) * rstd * (weight.unsafe_load(c) + weight_offset)
            )
            c += 1


def cpu_argmax_f32_simd[o_l: Origin](
    logits: Pointer[Float32, o_l],
    vocab_size: Int,
) -> Int32:
    """Vectorized 2x-unrolled 8-wide SIMD argmax with smallest-index tie breaking."""
    if vocab_size <= 0:
        return Int32(-1)
    if vocab_size < 8:
        var best_v = logits.unsafe_load(0)
        var best_i = Int32(0)
        for i in range(1, vocab_size):
            var v = logits.unsafe_load(i)
            if v > best_v:
                best_v = v
                best_i = Int32(i)
        return best_i

    comptime LANE_OFF0 = SIMD[DType.int32, 8](0, 1, 2, 3, 4, 5, 6, 7)
    comptime LANE_OFF1 = SIMD[DType.int32, 8](8, 9, 10, 11, 12, 13, 14, 15)
    comptime STEP_16 = SIMD[DType.int32, 8](16)
    comptime STEP_8 = SIMD[DType.int32, 8](8)

    var best_v0 = logits.unsafe_load[width=8](0)
    var best_i0 = LANE_OFF0
    var i = 8

    if vocab_size >= 16:
        var best_v1 = logits.unsafe_load[width=8](8)
        var best_i1 = LANE_OFF1
        var cur_i0 = LANE_OFF0 + STEP_16
        var cur_i1 = LANE_OFF1 + STEP_16
        i = 16
        while i + 16 <= vocab_size:
            var v0 = logits.unsafe_load[width=8](i)
            var m0 = v0.gt(best_v0)
            best_v0 = m0.select(v0, best_v0)
            best_i0 = m0.select(cur_i0, best_i0)

            var v1 = logits.unsafe_load[width=8](i + 8)
            var m1 = v1.gt(best_v1)
            best_v1 = m1.select(v1, best_v1)
            best_i1 = m1.select(cur_i1, best_i1)

            cur_i0 += STEP_16
            cur_i1 += STEP_16
            i += 16

        var m_merge = best_v1.gt(best_v0) | (best_v1.eq(best_v0) & best_i1.lt(best_i0))
        best_v0 = m_merge.select(best_v1, best_v0)
        best_i0 = m_merge.select(best_i1, best_i0)

    var cur_i = SIMD[DType.int32, 8](Int32(i)) + LANE_OFF0
    while i + 8 <= vocab_size:
        var v = logits.unsafe_load[width=8](i)
        var m = v.gt(best_v0)
        best_v0 = m.select(v, best_v0)
        best_i0 = m.select(cur_i, best_i0)
        cur_i += STEP_8
        i += 8

    var best_v = best_v0[0]
    var best_idx = best_i0[0]
    for lane in range(1, 8):
        var lv = best_v0[lane]
        var li = best_i0[lane]
        if lv > best_v or (lv == best_v and li < best_idx):
            best_v = lv
            best_idx = li

    while i < vocab_size:
        var v = logits.unsafe_load(i)
        if v > best_v:
            best_v = v
            best_idx = Int32(i)
        i += 1

    return best_idx
