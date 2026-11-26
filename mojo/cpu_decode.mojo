"""SIMD CPU decode kernels: R4KV 4-bit multi-token attention, SuffixSpeculator, RMSNorm, argmax, HRQ decode."""
from std.ffi import _Global, external_call
from std.math import exp, round, sqrt
from std.memory import Allocation, Layout, Pointer, alloc, dealloc, stack_allocation
from std.sys.info import size_of
from hadamard import fwht_block_inplace
from runtime import (
    ALIGN_64,
    CpuThreadPool,
    ParallelRangeTask,
    _align64,
    _next_pow2_min64,
    _quantize_block_i16_xsum,
    default_num_threads,
    r4_quantize_pack_4b,
)
from hrq_cpu import (
    HrqScratch,
    _hrq_group_bytes,
    hrq_dispatch_prepped,
    hrq_fused_res_rmsnorm_prep,
    hrq_fused_swiglu_prep_pool,
    hrq_get_pool_ptr,
    hrq_get_scratch_ptr,
    hrq_prep_activations_pool,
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


def _r4kv_attn_qh_range[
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
    qh_start: Int,
    qh_end: Int,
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
    """Query-head sharded 4-bit R4KV decode attention for small n_kv_heads < num_threads."""
    var gqa_ratio = n_q_heads // n_kv_heads
    var half = padded_dim >> 1
    var n_groups = padded_dim >> 5
    var bpt = padded_dim >> 1
    var start_pos = seq_len - m_tokens
    var eff_sub = o_subspace_dim if o_subspace_dim <= padded_dim else padded_dim
    var groups_per_head = padded_dim // eff_sub

    var q_even = stack_allocation[8 * _R4_MAX_HALF, Float32]()
    var q_odd = stack_allocation[8 * _R4_MAX_HALF, Float32]()
    var acc_even = stack_allocation[8 * _R4_MAX_HALF, Float32]()
    var acc_odd = stack_allocation[8 * _R4_MAX_HALF, Float32]()
    var m_max = stack_allocation[8, Float32]()
    var l_sum = stack_allocation[8, Float32]()
    var seen = stack_allocation[8, UInt8]()
    var k_even = stack_allocation[_R4_MAX_HALF, Float32]()
    var k_odd = stack_allocation[_R4_MAX_HALF, Float32]()
    var v_even = stack_allocation[_R4_MAX_HALF, Float32]()
    var v_odd = stack_allocation[_R4_MAX_HALF, Float32]()
    var tmp_vec = stack_allocation[_R4_MAX_DIM, Float32]()

    for qh in range(qh_start, qh_end):
        var kvh = qh // gqa_ratio
        var kv_head_off = kvh * max_seq_len
        for mt in range(m_tokens):
            var q_src = q_in.unsafe_offset((qh * m_tokens + mt) * padded_dim)
            if q_is_rotated:
                _deinterleave_vec(
                    q_src, q_even.unsafe_offset(mt * half), q_odd.unsafe_offset(mt * half), padded_dim
                )
            else:
                var d = 0
                while d + 8 <= padded_dim:
                    tmp_vec.unsafe_store[width=8](d, q_src.unsafe_load[width=8](d))
                    d += 8
                fwht_block_inplace(tmp_vec, padded_dim)
                _deinterleave_vec(
                    tmp_vec, q_even.unsafe_offset(mt * half), q_odd.unsafe_offset(mt * half), padded_dim
                )
            var ae = acc_even.unsafe_offset(mt * half)
            var ao = acc_odd.unsafe_offset(mt * half)
            var i = 0
            while i + 8 <= half:
                ae.unsafe_store[width=8](i, SIMD[DType.float32, 8](0.0))
                ao.unsafe_store[width=8](i, SIMD[DType.float32, 8](0.0))
                i += 8
            m_max.unsafe_store(mt, Float32(-1e30))
            l_sum.unsafe_store(mt, Float32(0.0))
            seen.unsafe_store(mt, UInt8(0))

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
            var m_start = (t - start_pos) if t > start_pos else 0
            for mt in range(m_start, m_tokens):
                var dot = _dot_split_simd(
                    q_even.unsafe_offset(mt * half),
                    q_odd.unsafe_offset(mt * half),
                    k_even,
                    k_odd,
                    half,
                )
                var score = dot * attn_scale
                var m_cur = m_max.unsafe_load(mt)
                var l_cur = l_sum.unsafe_load(mt)
                var is_first = seen.unsafe_load(mt) == UInt8(0)
                if is_first or score > m_cur:
                    var alpha = Float32(0.0) if is_first else exp(m_cur - score)
                    m_max.unsafe_store(mt, score)
                    l_sum.unsafe_store(mt, l_cur * alpha + Float32(1.0))
                    seen.unsafe_store(mt, UInt8(1))
                    _axpy_split_rescale(
                        acc_even.unsafe_offset(mt * half),
                        acc_odd.unsafe_offset(mt * half),
                        v_even,
                        v_odd,
                        alpha,
                        half,
                    )
                else:
                    var w = exp(score - m_cur)
                    l_sum.unsafe_store(mt, l_cur + w)
                    _axpy_split_add(
                        acc_even.unsafe_offset(mt * half),
                        acc_odd.unsafe_offset(mt * half),
                        v_even,
                        v_odd,
                        w,
                        half,
                    )

        for mt in range(m_tokens):
            var l_val = l_sum.unsafe_load(mt)
            var inv_l = Float32(1.0) / (l_val if l_val > Float32(1e-12) else Float32(1e-12))
            _interleave_scale_vec(
                acc_even.unsafe_offset(mt * half),
                acc_odd.unsafe_offset(mt * half),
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
                var sc_dst = out_scales.unsafe_offset((mt * n_q_heads + qh) * groups_per_head)
                var sm_dst = out_sum.unsafe_offset((mt * n_q_heads + qh) * groups_per_head)
                for gb in range(groups_per_head):
                    var off = gb * eff_sub
                    var qres = _quantize_block_i16_xsum(
                        tmp_vec.unsafe_offset(off), q_dst.unsafe_offset(off), eff_sub
                    )
                    sc_dst.unsafe_store(gb, qres[0])
                    sm_dst.unsafe_store(gb, qres[1])


@fieldwise_init
struct _R4KVAttnQHeadTask[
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
        _r4kv_attn_qh_range[Self.scale_dtype](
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
    var eff_t = num_threads if (num_threads > 0 and num_threads < pool.num_threads) else pool.num_threads
    if n_kv_heads < eff_t and n_q_heads > n_kv_heads:
        var qtask = _R4KVAttnQHeadTask[scale_dtype](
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
        pool.parallel_for_steal(n_q_heads, 1, qtask, max_threads=num_threads, min_items=2)
        return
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
    pool.parallel_for_steal(n_kv_heads, 1, task, max_threads=num_threads, min_items=2)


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


# ============================================================================
# Whole-Model HRQ CPU Decode Engine
# ============================================================================

struct _HrqDecodeWorkspace(Movable):
    """Single-slab 64-byte-aligned workspace reused across HRQ forward calls."""

    var total_bytes: Int
    var cap_m: Int
    var cap_h: Int
    var cap_qkv: Int
    var cap_qrot: Int
    var cap_attn: Int
    var cap_gu: Int
    var off_pending: Int
    var off_qkv: Int
    var off_qrot: Int
    var off_attn: Int
    var off_gu: Int
    var slab: Allocation[UInt8, alignment=ALIGN_64]

    def __init__(out self):
        self.total_bytes = 64
        self.cap_m = 0
        self.cap_h = 0
        self.cap_qkv = 0
        self.cap_qrot = 0
        self.cap_attn = 0
        self.cap_gu = 0
        self.off_pending = 0
        self.off_qkv = 0
        self.off_qrot = 0
        self.off_attn = 0
        self.off_gu = 0
        self.slab = alloc(Layout[UInt8, alignment=ALIGN_64](count=64))

    def ensure(
        mut self,
        m_cap: Int,
        h: Int,
        qkv_dim: Int,
        qrot_elems: Int,
        q_dim: Int,
        gu_dim: Int,
    ):
        if (
            m_cap <= self.cap_m
            and h <= self.cap_h
            and qkv_dim <= self.cap_qkv
            and qrot_elems <= self.cap_qrot
            and q_dim <= self.cap_attn
            and gu_dim <= self.cap_gu
        ):
            return
        var nm = m_cap if m_cap > self.cap_m else self.cap_m
        var nh = h if h > self.cap_h else self.cap_h
        var nqkv = qkv_dim if qkv_dim > self.cap_qkv else self.cap_qkv
        var nqr = qrot_elems if qrot_elems > self.cap_qrot else self.cap_qrot
        var na = q_dim if q_dim > self.cap_attn else self.cap_attn
        var ngu = gu_dim if gu_dim > self.cap_gu else self.cap_gu

        var cur = 0
        var op = cur
        cur += _align64(nm * nh * 4)
        var oqkv = cur
        cur += _align64(nm * nqkv * 4)
        var oqr = cur
        cur += _align64(nm * nqr * 4)
        var oa = cur
        cur += _align64(nm * na * 4)
        var ogu = cur
        cur += _align64(nm * ngu * 4)
        if cur < 64:
            cur = 64

        var new_slab = alloc(Layout[UInt8, alignment=ALIGN_64](count=cur))
        dealloc(self.slab^)
        self.slab = new_slab^
        self.total_bytes = cur
        self.cap_m = nm
        self.cap_h = nh
        self.cap_qkv = nqkv
        self.cap_qrot = nqr
        self.cap_attn = na
        self.cap_gu = ngu
        self.off_pending = op
        self.off_qkv = oqkv
        self.off_qrot = oqr
        self.off_attn = oa
        self.off_gu = ogu

    def __deinit__(deinit self):
        dealloc(self.slab^)

    @always_inline
    def pending_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=Int(self.slab.unsafe_ptr()) + self.off_pending
        )

    @always_inline
    def qkv_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=Int(self.slab.unsafe_ptr()) + self.off_qkv
        )

    @always_inline
    def qrot_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=Int(self.slab.unsafe_ptr()) + self.off_qrot
        )

    @always_inline
    def attn_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=Int(self.slab.unsafe_ptr()) + self.off_attn
        )

    @always_inline
    def gu_f32(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](
            unsafe_from_address=Int(self.slab.unsafe_ptr()) + self.off_gu
        )


def _init_hrq_ws_addr() -> Int:
    return 0


comptime _HRQ_WS_SLOT = _Global["loom_hrq_ws_slot", _init_hrq_ws_addr]()


def _get_hrq_workspace(
    m_cap: Int, h: Int, qkv_dim: Int, qrot_elems: Int, q_dim: Int, gu_dim: Int
) -> Int:
    try:
        var slot = _HRQ_WS_SLOT.get_or_create_ptr()
        var addr = slot[]
        if addr == 0:
            addr = external_call["malloc", Int](size_of[_HrqDecodeWorkspace]())
            if addr == 0:
                return 0
            var ptr = Pointer[_HrqDecodeWorkspace, MutAnyOrigin](unsafe_from_address=addr)
            ptr.unsafe_write(_HrqDecodeWorkspace())
            slot[] = addr
        var ws = Pointer[_HrqDecodeWorkspace, MutAnyOrigin](unsafe_from_address=addr)
        ws[].ensure(m_cap, h, qkv_dim, qrot_elems, q_dim, gu_dim)
        return addr
    except:
        return 0


@always_inline
def _hrq_head_rmsnorm_inplace[m_b: MutOrigin](
    buf: Pointer[Float32, m_b],
    weight: Pointer[Float32, ImmutAnyOrigin],
    head_dim: Int,
    eps: Float32,
):
    var acc = SIMD[DType.float32, 8](0.0)
    var d = 0
    while d + 8 <= head_dim:
        var v = buf.unsafe_load[width=8](d)
        acc += v * v
        d += 8
    var ss = acc.reduce_add()
    while d < head_dim:
        var v = buf.unsafe_load(d)
        ss += v * v
        d += 1
    var rstd = Float32(1.0) / sqrt(ss / Float32(head_dim) + eps)
    var vr = SIMD[DType.float32, 8](rstd)
    d = 0
    while d + 8 <= head_dim:
        buf.unsafe_store[width=8](d, buf.unsafe_load[width=8](d) * vr * weight.unsafe_load[width=8](d))
        d += 8
    while d < head_dim:
        buf.unsafe_store(d, buf.unsafe_load(d) * rstd * weight.unsafe_load(d))
        d += 1


@always_inline
def _hrq_half_rope_inplace[m_b: MutOrigin](
    buf: Pointer[Float32, m_b],
    cos_row: Pointer[Float32, ImmutAnyOrigin],
    sin_row: Pointer[Float32, ImmutAnyOrigin],
    head_dim: Int,
):
    """Apply half-split RoPE using compact [D/2] cos and sin rows."""
    var half = head_dim >> 1
    var d = 0
    while d + 8 <= half:
        var x0 = buf.unsafe_load[width=8](d)
        var x1 = buf.unsafe_load[width=8](d + half)
        var c = cos_row.unsafe_load[width=8](d)
        var s = sin_row.unsafe_load[width=8](d)
        buf.unsafe_store[width=8](d, x0 * c - x1 * s)
        buf.unsafe_store[width=8](d + half, x1 * c + x0 * s)
        d += 8
    while d < half:
        var x0 = buf.unsafe_load(d)
        var x1 = buf.unsafe_load(d + half)
        var c = cos_row.unsafe_load(d)
        var s = sin_row.unsafe_load(d)
        buf.unsafe_store(d, x0 * c - x1 * s)
        buf.unsafe_store(d + half, x1 * c + x0 * s)
        d += 1


@always_inline
def _r8_quantize_pack_8b(
    vec: Pointer[Float32, ImmutAnyOrigin],
    dst_i8: Pointer[Int8, MutAnyOrigin],
    dst_scales: Pointer[Float16, MutAnyOrigin],
    padded_dim: Int,
):
    var n_groups = padded_dim >> 5
    for g in range(n_groups):
        var base = g << 5
        var v0 = vec.unsafe_load[width=8](base)
        var v1 = vec.unsafe_load[width=8](base + 8)
        var v2 = vec.unsafe_load[width=8](base + 16)
        var v3 = vec.unsafe_load[width=8](base + 24)
        var amax = max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))).reduce_max()
        var sc = amax * Float32(1.0 / 127.0) if amax > Float32(1e-8) else Float32(1.0)
        var inv = Float32(127.0) / amax if amax > Float32(1e-8) else Float32(0.0)
        dst_scales.unsafe_store(g, sc.cast[DType.float16]())
        var vi = SIMD[DType.float32, 8](inv)
        for seg in range(4):
            var q = (
                round(vec.unsafe_load[width=8](base + seg * 8) * vi)
                .clamp(Float32(-127.0), Float32(127.0))
                .cast[DType.int32]()
                .cast[DType.int8]()
            )
            dst_i8.unsafe_store[width=8](base + seg * 8, q)


def _hrq_qk_norm_rope_kv_pack(
    qkv_f32: Pointer[Float32, ImmutAnyOrigin],
    q_norm_w_addr: Int,
    k_norm_w_addr: Int,
    cos_addr: Int,
    sin_addr: Int,
    q_rot_out: Pointer[Float32, MutAnyOrigin],
    k_packed: Pointer[UInt8, MutAnyOrigin],
    k_scales: Pointer[Float16, MutAnyOrigin],
    v_packed: Pointer[UInt8, MutAnyOrigin],
    v_scales: Pointer[Float16, MutAnyOrigin],
    pos_start: Int,
    m_tokens: Int,
    h_q: Int,
    h_kv: Int,
    head_dim: Int,
    padded_dim: Int,
    max_seq: Int,
    rms_eps: Float32,
    kv_bits: Int,
):
    """Fused Q/K RMSNorm + compact [max_seq, D/2] RoPE + optional FWHT + KV pack (4b/8b/16b)."""
    var q_dim = h_q * head_dim
    var kv_dim = h_kv * head_dim
    var qkv_dim = q_dim + 2 * kv_dim
    var half = head_dim >> 1
    var n_groups = padded_dim >> 5
    var bpt4 = padded_dim >> 1
    var has_rope = cos_addr != 0 and sin_addr != 0
    var has_qn = q_norm_w_addr != 0
    var has_kn = k_norm_w_addr != 0
    var do_rot = kv_bits != 16
    var q_out_dim = padded_dim if do_rot else head_dim

    var vec = stack_allocation[_R4_MAX_DIM, Float32]()
    var vec_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(vec))

    for mt in range(m_tokens):
        var tok_pos = pos_start + mt
        var slot_pos = tok_pos if tok_pos < max_seq else (tok_pos % max_seq)

        # Q heads -> q_rot_out[h, mt, :]
        var q_tok = qkv_f32.unsafe_offset(mt * qkv_dim)
        for h in range(h_q):
            var src = q_tok.unsafe_offset(h * head_dim)
            var d = 0
            while d + 8 <= head_dim:
                vec.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
                d += 8
            while d < head_dim:
                vec.unsafe_store(d, src.unsafe_load(d))
                d += 1
            while d < q_out_dim:
                vec.unsafe_store(d, Float32(0.0))
                d += 1
            if has_qn:
                _hrq_head_rmsnorm_inplace(
                    vec, Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=q_norm_w_addr), head_dim, rms_eps
                )
            if has_rope:
                var cos_row = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=cos_addr).unsafe_offset(
                    slot_pos * half
                )
                var sin_row = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sin_addr).unsafe_offset(
                    slot_pos * half
                )
                _hrq_half_rope_inplace(vec, cos_row, sin_row, head_dim)
            if do_rot:
                fwht_block_inplace(vec, padded_dim)
            var dst = q_rot_out.unsafe_offset((h * m_tokens + mt) * q_out_dim)
            d = 0
            while d + 8 <= q_out_dim:
                dst.unsafe_store[width=8](d, vec.unsafe_load[width=8](d))
                d += 8
            while d < q_out_dim:
                dst.unsafe_store(d, vec.unsafe_load(d))
                d += 1

        # K heads
        var k_tok = qkv_f32.unsafe_offset(mt * qkv_dim + q_dim)
        for h in range(h_kv):
            var src = k_tok.unsafe_offset(h * head_dim)
            var d = 0
            while d + 8 <= head_dim:
                vec.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
                d += 8
            while d < head_dim:
                vec.unsafe_store(d, src.unsafe_load(d))
                d += 1
            while d < padded_dim:
                vec.unsafe_store(d, Float32(0.0))
                d += 1
            if has_kn:
                _hrq_head_rmsnorm_inplace(
                    vec, Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=k_norm_w_addr), head_dim, rms_eps
                )
            if has_rope:
                var cos_row = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=cos_addr).unsafe_offset(
                    slot_pos * half
                )
                var sin_row = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sin_addr).unsafe_offset(
                    slot_pos * half
                )
                _hrq_half_rope_inplace(vec, cos_row, sin_row, head_dim)
            var slot = h * max_seq + slot_pos
            if kv_bits == 4:
                fwht_block_inplace(vec, padded_dim)
                r4_quantize_pack_4b[DType.float16](
                    vec_immut,
                    k_packed.unsafe_offset(slot * bpt4),
                    k_scales.unsafe_offset(slot * n_groups),
                    padded_dim,
                )
            elif kv_bits == 8:
                fwht_block_inplace(vec, padded_dim)
                _r8_quantize_pack_8b(
                    vec_immut,
                    k_packed.unsafe_bitcast[Int8]().unsafe_offset(slot * padded_dim),
                    k_scales.unsafe_offset(slot * n_groups),
                    padded_dim,
                )
            else:
                var dst16 = k_packed.unsafe_bitcast[Float16]().unsafe_offset(slot * head_dim)
                d = 0
                while d + 8 <= head_dim:
                    dst16.unsafe_store[width=8](d, vec.unsafe_load[width=8](d).cast[DType.float16]())
                    d += 8
                while d < head_dim:
                    dst16.unsafe_store(d, vec.unsafe_load(d).cast[DType.float16]())
                    d += 1

        # V heads
        var v_tok = qkv_f32.unsafe_offset(mt * qkv_dim + q_dim + kv_dim)
        for h in range(h_kv):
            var src = v_tok.unsafe_offset(h * head_dim)
            var d = 0
            while d + 8 <= head_dim:
                vec.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
                d += 8
            while d < head_dim:
                vec.unsafe_store(d, src.unsafe_load(d))
                d += 1
            while d < padded_dim:
                vec.unsafe_store(d, Float32(0.0))
                d += 1
            var slot = h * max_seq + slot_pos
            if kv_bits == 4:
                fwht_block_inplace(vec, padded_dim)
                r4_quantize_pack_4b[DType.float16](
                    vec_immut,
                    v_packed.unsafe_offset(slot * bpt4),
                    v_scales.unsafe_offset(slot * n_groups),
                    padded_dim,
                )
            elif kv_bits == 8:
                fwht_block_inplace(vec, padded_dim)
                _r8_quantize_pack_8b(
                    vec_immut,
                    v_packed.unsafe_bitcast[Int8]().unsafe_offset(slot * padded_dim),
                    v_scales.unsafe_offset(slot * n_groups),
                    padded_dim,
                )
            else:
                var dst16 = v_packed.unsafe_bitcast[Float16]().unsafe_offset(slot * head_dim)
                d = 0
                while d + 8 <= head_dim:
                    dst16.unsafe_store[width=8](d, vec.unsafe_load[width=8](d).cast[DType.float16]())
                    d += 8
                while d < head_dim:
                    dst16.unsafe_store(d, vec.unsafe_load(d).cast[DType.float16]())
                    d += 1


@fieldwise_init
struct _HrqGenericKVAttnTask(ParallelRangeTask):
    var q_in: Int
    var kp: Int
    var ks: Int
    var vp: Int
    var vs: Int
    var out_f32: Int
    var h_q: Int
    var h_kv: Int
    var head_dim: Int
    var padded_dim: Int
    var seq_len: Int
    var max_seq: Int
    var m_tokens: Int
    var attn_scale: Float32
    var kv_bits: Int

    def run(self, qh_start: Int, qh_end: Int):
        var q_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.q_in)
        var out_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.out_f32)
        var gqa = self.h_q // self.h_kv
        var start_pos = self.seq_len - self.m_tokens
        var dim = self.padded_dim if self.kv_bits == 8 else self.head_dim
        var n_groups = self.padded_dim >> 5

        var acc = stack_allocation[8 * _R4_MAX_DIM, Float32]()
        var m_max = stack_allocation[8, Float32]()
        var l_sum = stack_allocation[8, Float32]()
        var seen = stack_allocation[8, UInt8]()
        var k_buf = stack_allocation[_R4_MAX_DIM, Float32]()
        var v_buf = stack_allocation[_R4_MAX_DIM, Float32]()

        var k_i8 = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.kp)
        var v_i8 = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.vp)
        var k_sc = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=self.ks)
        var v_sc = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=self.vs)
        var k_f16 = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=self.kp)
        var v_f16 = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=self.vp)

        for qh in range(qh_start, qh_end):
            var kvh = qh // gqa
            var kv_base = kvh * self.max_seq
            for mt in range(self.m_tokens):
                var a_row = acc.unsafe_offset(mt * dim)
                var d = 0
                while d + 8 <= dim:
                    a_row.unsafe_store[width=8](d, SIMD[DType.float32, 8](0.0))
                    d += 8
                while d < dim:
                    a_row.unsafe_store(d, Float32(0.0))
                    d += 1
                m_max.unsafe_store(mt, Float32(-1e30))
                l_sum.unsafe_store(mt, Float32(0.0))
                seen.unsafe_store(mt, UInt8(0))

            for t in range(self.seq_len):
                var slot_pos = t if t < self.max_seq else (t % self.max_seq)
                var kv_slot = kv_base + slot_pos
                if self.kv_bits == 8:
                    for g in range(n_groups):
                        var sk = SIMD[DType.float32, 8](k_sc.unsafe_load(kv_slot * n_groups + g).cast[DType.float32]())
                        var sv = SIMD[DType.float32, 8](v_sc.unsafe_load(kv_slot * n_groups + g).cast[DType.float32]())
                        var kb = k_i8.unsafe_offset(kv_slot * dim + g * 32)
                        var vb = v_i8.unsafe_offset(kv_slot * dim + g * 32)
                        for seg in range(4):
                            k_buf.unsafe_store[width=8](
                                g * 32 + seg * 8, kb.unsafe_load[width=8](seg * 8).cast[DType.float32]() * sk
                            )
                            v_buf.unsafe_store[width=8](
                                g * 32 + seg * 8, vb.unsafe_load[width=8](seg * 8).cast[DType.float32]() * sv
                            )
                else:
                    var kb16 = k_f16.unsafe_offset(kv_slot * dim)
                    var vb16 = v_f16.unsafe_offset(kv_slot * dim)
                    var d = 0
                    while d + 8 <= dim:
                        k_buf.unsafe_store[width=8](d, kb16.unsafe_load[width=8](d).cast[DType.float32]())
                        v_buf.unsafe_store[width=8](d, vb16.unsafe_load[width=8](d).cast[DType.float32]())
                        d += 8
                    while d < dim:
                        k_buf.unsafe_store(d, kb16.unsafe_load(d).cast[DType.float32]())
                        v_buf.unsafe_store(d, vb16.unsafe_load(d).cast[DType.float32]())
                        d += 1

                var m_start = (t - start_pos) if t > start_pos else 0
                for mt in range(m_start, self.m_tokens):
                    var q_row = q_ptr.unsafe_offset((qh * self.m_tokens + mt) * dim)
                    var d_acc = SIMD[DType.float32, 8](0.0)
                    var d = 0
                    while d + 8 <= dim:
                        d_acc += q_row.unsafe_load[width=8](d) * k_buf.unsafe_load[width=8](d)
                        d += 8
                    var dot = d_acc.reduce_add()
                    while d < dim:
                        dot += q_row.unsafe_load(d) * k_buf.unsafe_load(d)
                        d += 1
                    var score = dot * self.attn_scale
                    var m_cur = m_max.unsafe_load(mt)
                    var l_cur = l_sum.unsafe_load(mt)
                    var is_first = seen.unsafe_load(mt) == UInt8(0)
                    var a_row = acc.unsafe_offset(mt * dim)
                    if is_first or score > m_cur:
                        var alpha = Float32(0.0) if is_first else exp(m_cur - score)
                        m_max.unsafe_store(mt, score)
                        l_sum.unsafe_store(mt, l_cur * alpha + Float32(1.0))
                        seen.unsafe_store(mt, UInt8(1))
                        var va = SIMD[DType.float32, 8](alpha)
                        d = 0
                        while d + 8 <= dim:
                            a_row.unsafe_store[width=8](
                                d, a_row.unsafe_load[width=8](d) * va + v_buf.unsafe_load[width=8](d)
                            )
                            d += 8
                        while d < dim:
                            a_row.unsafe_store(d, a_row.unsafe_load(d) * alpha + v_buf.unsafe_load(d))
                            d += 1
                    else:
                        var w = exp(score - m_cur)
                        l_sum.unsafe_store(mt, l_cur + w)
                        var vw = SIMD[DType.float32, 8](w)
                        d = 0
                        while d + 8 <= dim:
                            a_row.unsafe_store[width=8](
                                d, a_row.unsafe_load[width=8](d) + v_buf.unsafe_load[width=8](d) * vw
                            )
                            d += 8
                        while d < dim:
                            a_row.unsafe_store(d, a_row.unsafe_load(d) + v_buf.unsafe_load(d) * w)
                            d += 1

            for mt in range(self.m_tokens):
                var l_val = l_sum.unsafe_load(mt)
                var inv_l = Float32(1.0) / (l_val if l_val > Float32(1e-12) else Float32(1e-12))
                var a_row = acc.unsafe_offset(mt * dim)
                var vi = SIMD[DType.float32, 8](inv_l)
                var d = 0
                while d + 8 <= dim:
                    a_row.unsafe_store[width=8](d, a_row.unsafe_load[width=8](d) * vi)
                    d += 8
                while d < dim:
                    a_row.unsafe_store(d, a_row.unsafe_load(d) * inv_l)
                    d += 1
                if self.kv_bits == 8:
                    fwht_block_inplace(a_row, self.padded_dim)
                var dst = out_ptr.unsafe_offset((mt * self.h_q + qh) * self.head_dim)
                d = 0
                while d + 8 <= self.head_dim:
                    dst.unsafe_store[width=8](d, a_row.unsafe_load[width=8](d))
                    d += 8
                while d < self.head_dim:
                    dst.unsafe_store(d, a_row.unsafe_load(d))
                    d += 1


@always_inline
def _hrq_fused_rmsnorm_linear(
    fmt: Int32,
    hidden: Pointer[Float32, MutAnyOrigin],
    pending_res: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[UInt16, ImmutAnyOrigin],
    sg_addr: Int,
    y_out: Pointer[Float32, MutAnyOrigin],
    m_tokens: Int,
    out_n: Int,
    in_k: Int,
    rms_eps: Float32,
    has_residual: Bool,
    scratch: Pointer[HrqScratch, MutAnyOrigin],
    pool_ptr: Int,
    eff_t: Int,
):
    var lut_m = scratch[].lut_ptr()
    var inv_m = scratch[].inv_s_ptr()
    var bias_m = scratch[].bias_ptr()
    var lut_i = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=Int(lut_m))
    var inv_i = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(inv_m))
    var bias_i = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(bias_m))

    var tok = 0
    while tok + 4 <= m_tokens:
        hrq_fused_res_rmsnorm_prep[4](
            fmt,
            hidden.unsafe_offset(tok * in_k),
            pending_res.unsafe_offset(tok * in_k),
            norm_w,
            sg_addr,
            lut_m,
            inv_m,
            bias_m,
            in_k,
            rms_eps,
            has_residual,
        )
        hrq_dispatch_prepped[4](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, in_k, pool_ptr, eff_t,
        )
        tok += 4
    while tok + 2 <= m_tokens:
        hrq_fused_res_rmsnorm_prep[2](
            fmt,
            hidden.unsafe_offset(tok * in_k),
            pending_res.unsafe_offset(tok * in_k),
            norm_w,
            sg_addr,
            lut_m,
            inv_m,
            bias_m,
            in_k,
            rms_eps,
            has_residual,
        )
        hrq_dispatch_prepped[2](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, in_k, pool_ptr, eff_t,
        )
        tok += 2
    if tok < m_tokens:
        hrq_fused_res_rmsnorm_prep[1](
            fmt,
            hidden.unsafe_offset(tok * in_k),
            pending_res.unsafe_offset(tok * in_k),
            norm_w,
            sg_addr,
            lut_m,
            inv_m,
            bias_m,
            in_k,
            rms_eps,
            has_residual,
        )
        hrq_dispatch_prepped[1](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, in_k, pool_ptr, eff_t,
        )


@always_inline
def _hrq_fused_swiglu_linear(
    fmt: Int32,
    gate_up: Pointer[Float32, ImmutAnyOrigin],
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[UInt16, ImmutAnyOrigin],
    sg_addr: Int,
    y_out: Pointer[Float32, MutAnyOrigin],
    m_tokens: Int,
    out_n: Int,
    inter_dim: Int,
    scratch: Pointer[HrqScratch, MutAnyOrigin],
    pool_ptr: Int,
    eff_t: Int,
):
    var lut_m = scratch[].lut_ptr()
    var inv_m = scratch[].inv_s_ptr()
    var bias_m = scratch[].bias_ptr()
    var lut_i = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=Int(lut_m))
    var inv_i = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(inv_m))
    var bias_i = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(bias_m))

    var tok = 0
    while tok + 4 <= m_tokens:
        hrq_fused_swiglu_prep_pool[4](
            fmt, gate_up.unsafe_offset(tok * 2 * inter_dim), sg_addr, lut_m, inv_m, bias_m, inter_dim, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[4](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, inter_dim, pool_ptr, eff_t,
        )
        tok += 4
    while tok + 2 <= m_tokens:
        hrq_fused_swiglu_prep_pool[2](
            fmt, gate_up.unsafe_offset(tok * 2 * inter_dim), sg_addr, lut_m, inv_m, bias_m, inter_dim, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[2](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, inter_dim, pool_ptr, eff_t,
        )
        tok += 2
    if tok < m_tokens:
        hrq_fused_swiglu_prep_pool[1](
            fmt, gate_up.unsafe_offset(tok * 2 * inter_dim), sg_addr, lut_m, inv_m, bias_m, inter_dim, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[1](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, inter_dim, pool_ptr, eff_t,
        )


@always_inline
def _hrq_linear_from_f32(
    fmt: Int32,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[UInt16, ImmutAnyOrigin],
    sg_addr: Int,
    y_out: Pointer[Float32, MutAnyOrigin],
    m_tokens: Int,
    out_n: Int,
    in_k: Int,
    apply_fwht: Bool,
    scratch: Pointer[HrqScratch, MutAnyOrigin],
    pool_ptr: Int,
    eff_t: Int,
):
    var lut_m = scratch[].lut_ptr()
    var inv_m = scratch[].inv_s_ptr()
    var bias_m = scratch[].bias_ptr()
    var lut_i = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=Int(lut_m))
    var inv_i = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(inv_m))
    var bias_i = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(bias_m))

    var tok = 0
    while tok + 4 <= m_tokens:
        hrq_prep_activations_pool[4](
            fmt, x_f32.unsafe_offset(tok * in_k), sg_addr, lut_m, inv_m, bias_m, in_k, apply_fwht, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[4](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, in_k, pool_ptr, eff_t,
        )
        tok += 4
    while tok + 2 <= m_tokens:
        hrq_prep_activations_pool[2](
            fmt, x_f32.unsafe_offset(tok * in_k), sg_addr, lut_m, inv_m, bias_m, in_k, apply_fwht, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[2](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, in_k, pool_ptr, eff_t,
        )
        tok += 2
    if tok < m_tokens:
        hrq_prep_activations_pool[1](
            fmt, x_f32.unsafe_offset(tok * in_k), sg_addr, lut_m, inv_m, bias_m, in_k, apply_fwht, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[1](
            fmt, w_ptr, sc_ptr, lut_i, inv_i, bias_i, y_out.unsafe_offset(tok * out_n),
            out_n, in_k, pool_ptr, eff_t,
        )


def cpu_forward_layers_hrq_m_impl(
    x_in_out: Pointer[Float32, MutAnyOrigin],
    m_tokens_i32: Int32,
    n_layers_i32: Int32,
    h_i32: Int32,
    h_q_i32: Int32,
    h_kv_i32: Int32,
    d_i32: Int32,
    inter_i32: Int32,
    pos_start_i32: Int32,
    max_seq_i32: Int32,
    rms_eps: Float32,
    has_qk_norm: Int32,
    kv_bits_i32: Int32,
    qkv_fmt: Int32,
    o_fmt: Int32,
    gu_fmt: Int32,
    down_fmt: Int32,
    in_norm_w_ptrs_addr: Int,
    post_norm_w_ptrs_addr: Int,
    q_norm_w_ptrs_addr: Int,
    k_norm_w_ptrs_addr: Int,
    qkv_packed_ptrs_addr: Int,
    qkv_scales_ptrs_addr: Int,
    qkv_signs_ptrs_addr: Int,
    o_packed_ptrs_addr: Int,
    o_scales_ptrs_addr: Int,
    o_signs_ptrs_addr: Int,
    gu_packed_ptrs_addr: Int,
    gu_scales_ptrs_addr: Int,
    gu_signs_ptrs_addr: Int,
    down_packed_ptrs_addr: Int,
    down_scales_ptrs_addr: Int,
    down_signs_ptrs_addr: Int,
    k_packed_ptrs_addr: Int,
    k_scales_ptrs_addr: Int,
    v_packed_ptrs_addr: Int,
    v_scales_ptrs_addr: Int,
    cos_addr: Int,
    sin_addr: Int,
    final_norm_w_addr: Int,
    lm_fmt: Int32,
    lm_vocab_i32: Int32,
    lm_packed_addr: Int,
    lm_scales_addr: Int,
    lm_signs_addr: Int,
    logits_out_addr: Int,
    last_only: Int32,
    n_threads_i32: Int32,
) -> Int32:
    """Execute all HRQ Transformer layers plus optional fused final RMSNorm and lm_head."""
    var m_tokens = Int(m_tokens_i32)
    var n_layers = Int(n_layers_i32)
    var h = Int(h_i32)
    var h_q = Int(h_q_i32)
    var h_kv = Int(h_kv_i32)
    var head_dim = Int(d_i32)
    var inter = Int(inter_i32)
    var pos_start = Int(pos_start_i32)
    var max_seq = Int(max_seq_i32)
    var kv_bits = Int(kv_bits_i32)
    var lm_vocab = Int(lm_vocab_i32)

    if Int(x_in_out) == 0 or m_tokens <= 0 or h <= 0 or (h & 127) != 0:
        return Int32(-1)
    if n_layers < 0:
        return Int32(-1)
    if n_layers > 0:
        if h_q <= 0 or h_kv <= 0 or head_dim <= 0 or inter <= 0 or max_seq <= 0:
            return Int32(-1)
        if ((h_q * head_dim) & 127) != 0 or (inter & 127) != 0:
            return Int32(-1)
        if (
            in_norm_w_ptrs_addr == 0
            or post_norm_w_ptrs_addr == 0
            or qkv_packed_ptrs_addr == 0
            or qkv_scales_ptrs_addr == 0
            or o_packed_ptrs_addr == 0
            or o_scales_ptrs_addr == 0
            or gu_packed_ptrs_addr == 0
            or gu_scales_ptrs_addr == 0
            or down_packed_ptrs_addr == 0
            or down_scales_ptrs_addr == 0
            or k_packed_ptrs_addr == 0
            or v_packed_ptrs_addr == 0
        ):
            return Int32(-2)
        if (
            _hrq_group_bytes(qkv_fmt) < 0
            or _hrq_group_bytes(o_fmt) < 0
            or _hrq_group_bytes(gu_fmt) < 0
            or _hrq_group_bytes(down_fmt) < 0
        ):
            return Int32(-3)

    var eff_t = Int(n_threads_i32) if Int(n_threads_i32) > 0 else default_num_threads()
    var pool_ptr = hrq_get_pool_ptr(eff_t)

    var q_dim = h_q * head_dim if n_layers > 0 else h
    var kv_dim = h_kv * head_dim if n_layers > 0 else 0
    var qkv_dim = q_dim + 2 * kv_dim
    var padded_hd = _next_pow2_min64(head_dim) if n_layers > 0 else 64
    var max_k = h
    if q_dim > max_k:
        max_k = q_dim
    if inter > max_k:
        max_k = inter
    var max_ng = max_k >> 7

    var sc_addr = hrq_get_scratch_ptr(max_ng, 4 if m_tokens >= 4 else (2 if m_tokens >= 2 else 1))
    if sc_addr == 0:
        return Int32(-4)
    var scratch = Pointer[HrqScratch, MutAnyOrigin](unsafe_from_address=sc_addr)

    if n_layers > 0:
        var m_cap = 8 if m_tokens > 8 else m_tokens
        var ws_addr = _get_hrq_workspace(m_cap, h, qkv_dim, h_q * padded_hd, q_dim, 2 * inter)
        if ws_addr == 0:
            return Int32(-4)
        var ws = Pointer[_HrqDecodeWorkspace, MutAnyOrigin](unsafe_from_address=ws_addr)
        var pending_res = ws[].pending_f32()
        var pending_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(pending_res))
        var qkv_f32 = ws[].qkv_f32()
        var qkv_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(qkv_f32))
        var q_rot = ws[].qrot_f32()
        var q_rot_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(q_rot))
        var attn_out = ws[].attn_f32()
        var attn_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(attn_out))
        var gate_up = ws[].gu_f32()
        var gu_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(gate_up))

        var dummy_i16 = stack_allocation[1, Int16]()
        var dummy_f32 = stack_allocation[1, Float32]()
        var dummy_i32 = stack_allocation[1, Int32]()
        var dummy_i8_buf = stack_allocation[1, Int8]()
        var dummy_i8 = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=Int(dummy_i8_buf))
        var dummy_f16_buf = stack_allocation[1, Float16]()

        var in_norm_w_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=in_norm_w_ptrs_addr)
        var post_norm_w_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=post_norm_w_ptrs_addr)
        var qkv_packed_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=qkv_packed_ptrs_addr)
        var qkv_scales_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=qkv_scales_ptrs_addr)
        var o_packed_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=o_packed_ptrs_addr)
        var o_scales_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=o_scales_ptrs_addr)
        var gu_packed_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=gu_packed_ptrs_addr)
        var gu_scales_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=gu_scales_ptrs_addr)
        var down_packed_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=down_packed_ptrs_addr)
        var down_scales_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=down_scales_ptrs_addr)
        var k_packed_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=k_packed_ptrs_addr)
        var v_packed_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=v_packed_ptrs_addr)

        var attn_scale = Float32(1.0) / sqrt(Float32(head_dim))
        var qk_norm_en = has_qk_norm != Int32(0)
        var has_qn_arr = qk_norm_en and q_norm_w_ptrs_addr != 0
        var has_kn_arr = qk_norm_en and k_norm_w_ptrs_addr != 0

        var tok_off = 0
        while tok_off < m_tokens:
            var chunk = m_tokens - tok_off
            if chunk > 8:
                chunk = 8
            var h_chunk = x_in_out.unsafe_offset(tok_off * h)
            var cur_pos = pos_start + tok_off
            var seq_len = cur_pos + chunk

            for l in range(n_layers):
                var in_nw = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(in_norm_w_ptrs.unsafe_load(l)))
                var post_nw = Pointer[Float32, ImmutAnyOrigin](
                    unsafe_from_address=Int(post_norm_w_ptrs.unsafe_load(l))
                )
                var q_nw_addr = (
                    Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=q_norm_w_ptrs_addr).unsafe_load(l))
                    if has_qn_arr
                    else 0
                )
                var k_nw_addr = (
                    Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=k_norm_w_ptrs_addr).unsafe_load(l))
                    if has_kn_arr
                    else 0
                )
                var qkv_sg_addr = (
                    Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=qkv_signs_ptrs_addr).unsafe_load(l))
                    if qkv_signs_ptrs_addr != 0
                    else 0
                )
                var o_sg_addr = (
                    Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=o_signs_ptrs_addr).unsafe_load(l))
                    if o_signs_ptrs_addr != 0
                    else 0
                )
                var gu_sg_addr = (
                    Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=gu_signs_ptrs_addr).unsafe_load(l))
                    if gu_signs_ptrs_addr != 0
                    else 0
                )
                var dn_sg_addr = (
                    Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=down_signs_ptrs_addr).unsafe_load(l))
                    if down_signs_ptrs_addr != 0
                    else 0
                )

                # 1. Optional residual add (prev down_proj) + input RMSNorm + QKV HRQ projection.
                _hrq_fused_rmsnorm_linear(
                    qkv_fmt,
                    h_chunk,
                    pending_immut,
                    in_nw,
                    Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(qkv_packed_ptrs.unsafe_load(l))),
                    Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=Int(qkv_scales_ptrs.unsafe_load(l))),
                    qkv_sg_addr,
                    qkv_f32,
                    chunk,
                    qkv_dim,
                    h,
                    rms_eps,
                    l > 0,
                    scratch,
                    pool_ptr,
                    eff_t,
                )

                # 2. Fused Q/K RMSNorm + compact RoPE + KV cache update.
                var kp_mut = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(k_packed_ptrs.unsafe_load(l)))
                var vp_mut = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(v_packed_ptrs.unsafe_load(l)))
                var ks_addr = (
                    Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=k_scales_ptrs_addr).unsafe_load(l))
                    if k_scales_ptrs_addr != 0
                    else 0
                )
                var vs_addr = (
                    Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=v_scales_ptrs_addr).unsafe_load(l))
                    if v_scales_ptrs_addr != 0
                    else 0
                )
                var ks_mut = Pointer[Float16, MutAnyOrigin](
                    unsafe_from_address=ks_addr if ks_addr != 0 else Int(dummy_f16_buf)
                )
                var vs_mut = Pointer[Float16, MutAnyOrigin](
                    unsafe_from_address=vs_addr if vs_addr != 0 else Int(dummy_f16_buf)
                )

                _hrq_qk_norm_rope_kv_pack(
                    qkv_immut,
                    q_nw_addr,
                    k_nw_addr,
                    cos_addr,
                    sin_addr,
                    q_rot,
                    kp_mut,
                    ks_mut,
                    vp_mut,
                    vs_mut,
                    cur_pos,
                    chunk,
                    h_q,
                    h_kv,
                    head_dim,
                    padded_hd,
                    max_seq,
                    rms_eps,
                    kv_bits,
                )

                # 3. Parallel decode attention.
                if kv_bits == 4:
                    var kp_i = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(kp_mut))
                    var ks_i = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=Int(ks_mut))
                    var vp_i = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(vp_mut))
                    var vs_i = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=Int(vs_mut))
                    if pool_ptr != 0 and eff_t > 1:
                        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
                        cpu_r4kv_decode_attn_m_pool[DType.float16](
                            q_rot_immut,
                            kp_i,
                            ks_i,
                            vp_i,
                            vs_i,
                            attn_out,
                            dummy_i16,
                            dummy_f32,
                            dummy_i32,
                            dummy_i8,
                            h_q,
                            h_kv,
                            head_dim,
                            seq_len,
                            max_seq,
                            chunk,
                            attn_scale,
                            pool[],
                            q_is_rotated=True,
                            skip_o_fwht=False,
                            quantize_out=False,
                            has_o_signs=False,
                            o_subspace_dim=128,
                            num_threads=eff_t,
                        )
                    else:
                        cpu_r4kv_decode_attn_m[DType.float16](
                            q_rot_immut,
                            kp_i,
                            ks_i,
                            vp_i,
                            vs_i,
                            attn_out,
                            dummy_i16,
                            dummy_f32,
                            dummy_i32,
                            dummy_i8,
                            h_q,
                            h_kv,
                            head_dim,
                            seq_len,
                            max_seq,
                            chunk,
                            attn_scale,
                            q_is_rotated=True,
                            skip_o_fwht=False,
                            quantize_out=False,
                            has_o_signs=False,
                            o_subspace_dim=128,
                            num_threads=1,
                        )
                else:
                    var atask = _HrqGenericKVAttnTask(
                        Int(q_rot),
                        Int(kp_mut),
                        Int(ks_mut),
                        Int(vp_mut),
                        Int(vs_mut),
                        Int(attn_out),
                        h_q,
                        h_kv,
                        head_dim,
                        padded_hd,
                        seq_len,
                        max_seq,
                        chunk,
                        attn_scale,
                        kv_bits,
                    )
                    if pool_ptr != 0 and eff_t > 1 and h_q >= 2:
                        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
                        pool[].parallel_for_steal(h_q, 1, atask, max_threads=eff_t, min_items=2)
                    else:
                        atask.run(0, h_q)

                # 4. o_proj HRQ GEMV -> pending_res.
                _hrq_linear_from_f32(
                    o_fmt,
                    attn_immut,
                    Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(o_packed_ptrs.unsafe_load(l))),
                    Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=Int(o_scales_ptrs.unsafe_load(l))),
                    o_sg_addr,
                    pending_res,
                    chunk,
                    h,
                    q_dim,
                    True,
                    scratch,
                    pool_ptr,
                    eff_t,
                )

                # 5. Fused residual (h += o_proj) + post_norm + gate_up HRQ projection.
                _hrq_fused_rmsnorm_linear(
                    gu_fmt,
                    h_chunk,
                    pending_immut,
                    post_nw,
                    Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(gu_packed_ptrs.unsafe_load(l))),
                    Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=Int(gu_scales_ptrs.unsafe_load(l))),
                    gu_sg_addr,
                    gate_up,
                    chunk,
                    2 * inter,
                    h,
                    rms_eps,
                    True,
                    scratch,
                    pool_ptr,
                    eff_t,
                )

                # 6. Fused SwiGLU + down_proj HRQ projection -> pending_res.
                _hrq_fused_swiglu_linear(
                    down_fmt,
                    gu_immut,
                    Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(down_packed_ptrs.unsafe_load(l))),
                    Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=Int(down_scales_ptrs.unsafe_load(l))),
                    dn_sg_addr,
                    pending_res,
                    chunk,
                    h,
                    inter,
                    scratch,
                    pool_ptr,
                    eff_t,
                )

            # Final layer residual add into h_chunk.
            var tot = chunk * h
            var idx = 0
            while idx + 8 <= tot:
                h_chunk.unsafe_store[width=8](
                    idx, h_chunk.unsafe_load[width=8](idx) + pending_res.unsafe_load[width=8](idx)
                )
                idx += 8
            while idx < tot:
                h_chunk.unsafe_store(idx, h_chunk.unsafe_load(idx) + pending_res.unsafe_load(idx))
                idx += 1

            tok_off += chunk

    # Optional final RMSNorm (in-place on x_in_out).
    if final_norm_w_addr != 0:
        cpu_rmsnorm_f32_fast(
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(x_in_out)),
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=final_norm_w_addr),
            x_in_out,
            m_tokens,
            h,
            rms_eps,
            Float32(0.0),
        )

    # Optional fused lm_head projection.
    if (
        lm_vocab > 0
        and logits_out_addr != 0
        and lm_packed_addr != 0
        and lm_scales_addr != 0
    ):
        if _hrq_group_bytes(lm_fmt) < 0:
            return Int32(-3)
        var x_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(x_in_out))
        var lm_p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=lm_packed_addr)
        var lm_s = Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=lm_scales_addr)
        var logits_m = Pointer[Float32, MutAnyOrigin](unsafe_from_address=logits_out_addr)
        if last_only != Int32(0):
            _hrq_linear_from_f32(
                lm_fmt,
                x_immut.unsafe_offset((m_tokens - 1) * h),
                lm_p,
                lm_s,
                lm_signs_addr,
                logits_m,
                1,
                lm_vocab,
                h,
                True,
                scratch,
                pool_ptr,
                eff_t,
            )
        else:
            _hrq_linear_from_f32(
                lm_fmt,
                x_immut,
                lm_p,
                lm_s,
                lm_signs_addr,
                logits_m,
                m_tokens,
                lm_vocab,
                h,
                True,
                scratch,
                pool_ptr,
                eff_t,
            )

    return Int32(0)

