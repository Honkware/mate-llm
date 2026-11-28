"""SIMD CPU decode kernels: R4KV 4-bit multi-token attention, SuffixSpeculator, RMSNorm, argmax, HRQ decode."""
from std.ffi import _Global, external_call
from std.math import exp, log, round, sqrt
from std.memory import Allocation, Layout, Pointer, alloc, bitcast, dealloc, stack_allocation
from std.sys.info import CompilationTarget, size_of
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
    HRQ_ACT_GELU,
    HRQ_ACT_SILU,
    HRQ_ACT_SITU,
    HRQ_ACT_SITU_TANH,
    HrqScratch,
    _gelu_tanh_8,
    _hrq_group_bytes,
    _tanh_8,
    hrq_dispatch_prepped,
    hrq_fused_res_rmsnorm_prep,
    hrq_fused_swiglu_prep_pool,
    hrq_get_pool_ptr,
    hrq_get_scratch_ptr,
    hrq_prep_activations_pool,
)
from engram_cpu import (
    _bf16_to_f32,
    _f32_to_bf16_rne,
    engram_gather_decode_f32,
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


# Whole-Model HRQ CPU Decode Engine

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


comptime _HRQ_WS_SLOT = _Global["mate_hrq_ws_slot", _init_hrq_ws_addr]()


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


# Frontier Pure-CPU Decode Primitives: Inkling, GDN, Grouped MoE & Whole-Model

comptime FRONTIER_MIXER_ATTN: Int32 = 0
comptime FRONTIER_MIXER_INKLING: Int32 = 1
comptime FRONTIER_MIXER_GDN: Int32 = 2
comptime FRONTIER_MIXER_QSA: Int32 = 3

comptime FRONTIER_FFN_DENSE: Int32 = 0
comptime FRONTIER_FFN_MOE: Int32 = 1

comptime FRONTIER_RES_STANDARD: Int32 = 0
comptime FRONTIER_RES_INKLING_LOOP: Int32 = 1
comptime FRONTIER_RES_HYPER_GR4: Int32 = 2

comptime FRONTIER_DESC_STRIDE: Int = 64
comptime FRONTIER_F32_STRIDE: Int = 10

comptime _INK_MAX_DIM = 512
comptime _INK_MAX_REL_DIM = 32
comptime _INK_MAX_M = 8


@always_inline
def _tanh_scalar(x: Float32) -> Float32:
    var ax = -x if x < Float32(0.0) else x
    var e = exp(Float32(-2.0) * ax)
    var th = (Float32(1.0) - e) / (Float32(1.0) + e)
    return -th if x < Float32(0.0) else th


@always_inline
def _gelu_tanh_scalar(x: Float32) -> Float32:
    var z = Float32(0.7978845608028654) * (x + Float32(0.044715) * x * x * x)
    return Float32(0.5) * x * (Float32(1.0) + _tanh_scalar(z))


@always_inline
def _dot_f32_simd[o_a: Origin, o_b: Origin](
    a: Pointer[Float32, o_a],
    b: Pointer[Float32, o_b],
    n: Int,
) -> Float32:
    var acc0 = SIMD[DType.float32, 8](0.0)
    var acc1 = SIMD[DType.float32, 8](0.0)
    var acc2 = SIMD[DType.float32, 8](0.0)
    var acc3 = SIMD[DType.float32, 8](0.0)
    var i = 0
    while i + 32 <= n:
        acc0 += a.unsafe_load[width=8](i) * b.unsafe_load[width=8](i)
        acc1 += a.unsafe_load[width=8](i + 8) * b.unsafe_load[width=8](i + 8)
        acc2 += a.unsafe_load[width=8](i + 16) * b.unsafe_load[width=8](i + 16)
        acc3 += a.unsafe_load[width=8](i + 24) * b.unsafe_load[width=8](i + 24)
        i += 32
    while i + 8 <= n:
        acc0 += a.unsafe_load[width=8](i) * b.unsafe_load[width=8](i)
        i += 8
    var total = ((acc0 + acc1) + (acc2 + acc3)).reduce_add()
    while i < n:
        total += a.unsafe_load(i) * b.unsafe_load(i)
        i += 1
    return total


@always_inline
def _l2_clip_inplace[m_v: MutOrigin](
    v: Pointer[Float32, m_v],
    dim: Int,
    clip_val: Float32,
):
    if clip_val <= Float32(0.0):
        return
    var acc = SIMD[DType.float32, 8](0.0)
    var d = 0
    while d + 8 <= dim:
        var x = v.unsafe_load[width=8](d)
        acc += x * x
        d += 8
    var ss = acc.reduce_add()
    while d < dim:
        var x = v.unsafe_load(d)
        ss += x * x
        d += 1
    var norm = sqrt(ss + Float32(1e-12))
    if norm > clip_val:
        var sc = clip_val / norm
        var vsc = SIMD[DType.float32, 8](sc)
        d = 0
        while d + 8 <= dim:
            v.unsafe_store[width=8](d, v.unsafe_load[width=8](d) * vsc)
            d += 8
        while d < dim:
            v.unsafe_store(d, v.unsafe_load(d) * sc)
            d += 1


@always_inline
def _scaleless_rmsnorm_inplace[m_v: MutOrigin](
    v: Pointer[Float32, m_v],
    dim: Int,
    eps: Float32,
):
    if eps <= Float32(0.0) or dim <= 0:
        return
    var acc = SIMD[DType.float32, 8](0.0)
    var d = 0
    while d + 8 <= dim:
        var x = v.unsafe_load[width=8](d)
        acc += x * x
        d += 8
    var ss = acc.reduce_add()
    while d < dim:
        var x = v.unsafe_load(d)
        ss += x * x
        d += 1
    var rstd = Float32(1.0) / sqrt(ss / Float32(dim) + eps)
    var vr = SIMD[DType.float32, 8](rstd)
    d = 0
    while d + 8 <= dim:
        v.unsafe_store[width=8](d, v.unsafe_load[width=8](d) * vr)
        d += 8
    while d < dim:
        v.unsafe_store(d, v.unsafe_load(d) * rstd)
        d += 1


@always_inline
def _apply_act_mul_row[o_g: Origin, o_u: Origin, m_y: MutOrigin](
    gate: Pointer[Float32, o_g],
    up: Pointer[Float32, o_u],
    dst: Pointer[Float32, m_y],
    inter: Int,
    act_kind: Int32,
    gate_cap: Float32,
    up_cap: Float32,
):
    var v_one = SIMD[DType.float32, 8](1.0)
    var gcap = gate_cap if gate_cap > Float32(0.0) else Float32(4.0)
    var ucap = up_cap if up_cap > Float32(0.0) else Float32(25.0)
    var v_gcap = SIMD[DType.float32, 8](gcap)
    var v_ucap = SIMD[DType.float32, 8](ucap)
    var v_inv_gcap = SIMD[DType.float32, 8](Float32(1.0) / gcap)
    var v_inv_ucap = SIMD[DType.float32, 8](Float32(1.0) / ucap)
    var i = 0
    if act_kind == HRQ_ACT_SILU:
        while i + 8 <= inter:
            var gv = gate.unsafe_load[width=8](i)
            var uv = up.unsafe_load[width=8](i)
            dst.unsafe_store[width=8](i, gv * (v_one / (v_one + exp(-gv))) * uv)
            i += 8
        while i < inter:
            var gv = gate.unsafe_load(i)
            var uv = up.unsafe_load(i)
            dst.unsafe_store(i, gv * (Float32(1.0) / (Float32(1.0) + exp(-gv))) * uv)
            i += 1
    elif act_kind == HRQ_ACT_GELU:
        while i + 8 <= inter:
            var gv = gate.unsafe_load[width=8](i)
            var uv = up.unsafe_load[width=8](i)
            dst.unsafe_store[width=8](i, _gelu_tanh_8(gv) * uv)
            i += 8
        while i < inter:
            var gv = gate.unsafe_load(i)
            var uv = up.unsafe_load(i)
            dst.unsafe_store(i, _gelu_tanh_scalar(gv) * uv)
            i += 1
    elif act_kind == HRQ_ACT_SITU:
        while i + 8 <= inter:
            var gv = gate.unsafe_load[width=8](i).clamp(-v_gcap, v_gcap)
            var uv = up.unsafe_load[width=8](i).clamp(-v_ucap, v_ucap)
            dst.unsafe_store[width=8](i, gv * (v_one / (v_one + exp(-gv))) * uv)
            i += 8
        while i < inter:
            var gv = gate.unsafe_load(i)
            if gv > gcap:
                gv = gcap
            elif gv < -gcap:
                gv = -gcap
            var uv = up.unsafe_load(i)
            if uv > ucap:
                uv = ucap
            elif uv < -ucap:
                uv = -ucap
            dst.unsafe_store(i, gv * (Float32(1.0) / (Float32(1.0) + exp(-gv))) * uv)
            i += 1
    else:
        while i + 8 <= inter:
            var gv = v_gcap * _tanh_8(gate.unsafe_load[width=8](i) * v_inv_gcap)
            var uv = v_ucap * _tanh_8(up.unsafe_load[width=8](i) * v_inv_ucap)
            dst.unsafe_store[width=8](i, gv * (v_one / (v_one + exp(-gv))) * uv)
            i += 8
        while i < inter:
            var gv = gcap * _tanh_scalar(gate.unsafe_load(i) / gcap)
            var uv = ucap * _tanh_scalar(up.unsafe_load(i) / ucap)
            dst.unsafe_store(i, gv * (Float32(1.0) / (Float32(1.0) + exp(-gv))) * uv)
            i += 1


@fieldwise_init
struct _Fp32MatMulRowsTask(ParallelRangeTask):
    var x_addr: Int
    var w_addr: Int
    var y_addr: Int
    var m_tokens: Int
    var out_n: Int
    var in_k: Int

    def run(self, row_start: Int, row_end: Int):
        var x = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.x_addr)
        var w = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.w_addr)
        var y = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.y_addr)
        var m = self.m_tokens
        var k = self.in_k
        var n = self.out_n

        # Stream each weight row once across all M tokens sharing it.
        if m == 1:
            for r in range(row_start, row_end):
                y.unsafe_store(r, _dot_f32_simd(x, w.unsafe_offset(r * k), k))
            return

        for r in range(row_start, row_end):
            var wr = w.unsafe_offset(r * k)
            var mt = 0
            while mt + 4 <= m:
                var x0 = x.unsafe_offset((mt + 0) * k)
                var x1 = x.unsafe_offset((mt + 1) * k)
                var x2 = x.unsafe_offset((mt + 2) * k)
                var x3 = x.unsafe_offset((mt + 3) * k)
                var a0 = SIMD[DType.float32, 8](0.0)
                var a1 = SIMD[DType.float32, 8](0.0)
                var a2 = SIMD[DType.float32, 8](0.0)
                var a3 = SIMD[DType.float32, 8](0.0)
                var i = 0
                while i + 8 <= k:
                    var wv = wr.unsafe_load[width=8](i)
                    a0 += x0.unsafe_load[width=8](i) * wv
                    a1 += x1.unsafe_load[width=8](i) * wv
                    a2 += x2.unsafe_load[width=8](i) * wv
                    a3 += x3.unsafe_load[width=8](i) * wv
                    i += 8
                var s0 = a0.reduce_add()
                var s1 = a1.reduce_add()
                var s2 = a2.reduce_add()
                var s3 = a3.reduce_add()
                while i < k:
                    var wv = wr.unsafe_load(i)
                    s0 += x0.unsafe_load(i) * wv
                    s1 += x1.unsafe_load(i) * wv
                    s2 += x2.unsafe_load(i) * wv
                    s3 += x3.unsafe_load(i) * wv
                    i += 1
                y.unsafe_store((mt + 0) * n + r, s0)
                y.unsafe_store((mt + 1) * n + r, s1)
                y.unsafe_store((mt + 2) * n + r, s2)
                y.unsafe_store((mt + 3) * n + r, s3)
                mt += 4
            while mt < m:
                var xm = x.unsafe_offset(mt * k)
                y.unsafe_store(mt * n + r, _dot_f32_simd(xm, wr, k))
                mt += 1


def _fp32_linear_m(
    x_addr: Int,
    w_addr: Int,
    y_addr: Int,
    m_tokens: Int,
    out_n: Int,
    in_k: Int,
    pool_ptr: Int,
    eff_t: Int,
):
    var task = _Fp32MatMulRowsTask(x_addr, w_addr, y_addr, m_tokens, out_n, in_k)
    if pool_ptr != 0 and eff_t > 1 and out_n >= 32:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        pool[].parallel_for_steal(out_n, 16, task, max_threads=eff_t, min_items=32)
    else:
        task.run(0, out_n)


def _frontier_linear_m(
    fmt: Int32,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    w_addr: Int,
    sc_addr: Int,
    sg_addr: Int,
    y_out: Pointer[Float32, MutAnyOrigin],
    m_tokens: Int,
    out_n: Int,
    in_k: Int,
    pool_ptr: Int,
    eff_t: Int,
) -> Int32:
    if fmt == Int32(0):
        _fp32_linear_m(Int(x_f32), w_addr, Int(y_out), m_tokens, out_n, in_k, pool_ptr, eff_t)
        return Int32(0)
    if _hrq_group_bytes(fmt) < 0 or (in_k & 127) != 0:
        return Int32(-3)
    var ng = in_k >> 7
    var sc_ptr_addr = hrq_get_scratch_ptr(ng, 4 if m_tokens >= 4 else (2 if m_tokens >= 2 else 1))
    if sc_ptr_addr == 0:
        return Int32(-4)
    var scratch = Pointer[HrqScratch, MutAnyOrigin](unsafe_from_address=sc_ptr_addr)
    _hrq_linear_from_f32(
        fmt,
        x_f32,
        Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=w_addr),
        Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=sc_addr),
        sg_addr,
        y_out,
        m_tokens,
        out_n,
        in_k,
        True,
        scratch,
        pool_ptr,
        eff_t,
    )
    return Int32(0)


# 1. Inkling-2-Mini 4-Tap Dynamic Causal Convolution Ring Update

def cpu_inkling_dyn_conv4_impl(
    x_in: Pointer[Float32, ImmutAnyOrigin],
    ring_buf: Pointer[Float32, MutAnyOrigin],
    taps: Pointer[Float32, ImmutAnyOrigin],
    ring_pos: Pointer[Int64, MutAnyOrigin],
    residual_addr: Int,
    bias_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    m_tokens_i32: Int32,
    n_heads_i32: Int32,
    head_dim_i32: Int32,
    tap_mode_i32: Int32,
    update_ring_i32: Int32,
    advance_ring_pos_i32: Int32,
) -> Int32:
    """SIMD 4-tap dynamic causal conv over [M, H, D] with ring_buf [H, 4, D].

    tap_mode:
      0 = dyn_head    [M, H, 4]
      1 = static_head [H, 4]
      2 = static_ch   [H, D, 4]
      3 = dyn_ch      [M, H, D, 4]
    """
    var m_tokens = Int(m_tokens_i32)
    var n_heads = Int(n_heads_i32)
    var head_dim = Int(head_dim_i32)
    var tap_mode = Int(tap_mode_i32)
    if m_tokens <= 0 or n_heads <= 0 or head_dim <= 0 or tap_mode < 0 or tap_mode > 3:
        return Int32(-1)
    if Int(x_in) == 0 or Int(ring_buf) == 0 or Int(taps) == 0 or Int(ring_pos) == 0 or Int(out_f32) == 0:
        return Int32(-2)

    var pos0 = ring_pos.unsafe_load(0)
    var do_update = update_ring_i32 != Int32(0)
    var has_res = residual_addr != 0
    var has_bias = bias_addr != 0
    var res_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=residual_addr)
    var bias_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=bias_addr)

    var local_ring_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=4 * head_dim))
    var local_ring = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(local_ring_alloc.unsafe_ptr()))

    for h in range(n_heads):
        var head_ring = ring_buf.unsafe_offset(h * 4 * head_dim)
        var active_ring = head_ring
        if not do_update:
            var k = 0
            var tot = 4 * head_dim
            while k + 8 <= tot:
                local_ring.unsafe_store[width=8](k, head_ring.unsafe_load[width=8](k))
                k += 8
            while k < tot:
                local_ring.unsafe_store(k, head_ring.unsafe_load(k))
                k += 1
            active_ring = local_ring

        var b_row = bias_ptr.unsafe_offset(h * head_dim)

        for mt in range(m_tokens):
            var p = pos0 + Int64(mt)
            var s0 = Int((p + Int64(1)) & Int64(3))
            var s1 = Int((p + Int64(2)) & Int64(3))
            var s2 = Int((p + Int64(3)) & Int64(3))
            var s_cur = Int(p & Int64(3))

            var r0 = active_ring.unsafe_offset(s0 * head_dim)
            var r1 = active_ring.unsafe_offset(s1 * head_dim)
            var r2 = active_ring.unsafe_offset(s2 * head_dim)
            var r_cur = active_ring.unsafe_offset(s_cur * head_dim)

            var x_row = x_in.unsafe_offset((mt * n_heads + h) * head_dim)
            var y_row = out_f32.unsafe_offset((mt * n_heads + h) * head_dim)
            var res_row = res_ptr.unsafe_offset((mt * n_heads + h) * head_dim)

            if tap_mode == 0 or tap_mode == 1:
                var t_off = (mt * n_heads + h) * 4 if tap_mode == 0 else h * 4
                var w0 = taps.unsafe_load(t_off + 0)
                var w1 = taps.unsafe_load(t_off + 1)
                var w2 = taps.unsafe_load(t_off + 2)
                var w3 = taps.unsafe_load(t_off + 3)
                var vw0 = SIMD[DType.float32, 8](w0)
                var vw1 = SIMD[DType.float32, 8](w1)
                var vw2 = SIMD[DType.float32, 8](w2)
                var vw3 = SIMD[DType.float32, 8](w3)

                var d = 0
                while d + 8 <= head_dim:
                    var xv = x_row.unsafe_load[width=8](d)
                    var acc = (
                        r0.unsafe_load[width=8](d) * vw0
                        + r1.unsafe_load[width=8](d) * vw1
                        + r2.unsafe_load[width=8](d) * vw2
                        + xv * vw3
                    )
                    if has_bias:
                        acc += b_row.unsafe_load[width=8](d)
                    if has_res:
                        acc += res_row.unsafe_load[width=8](d)
                    y_row.unsafe_store[width=8](d, acc)
                    r_cur.unsafe_store[width=8](d, xv)
                    d += 8
                while d < head_dim:
                    var xv = x_row.unsafe_load(d)
                    var acc = (
                        r0.unsafe_load(d) * w0
                        + r1.unsafe_load(d) * w1
                        + r2.unsafe_load(d) * w2
                        + xv * w3
                    )
                    if has_bias:
                        acc += b_row.unsafe_load(d)
                    if has_res:
                        acc += res_row.unsafe_load(d)
                    y_row.unsafe_store(d, acc)
                    r_cur.unsafe_store(d, xv)
                    d += 1
            else:
                var t_base = (
                    (mt * n_heads + h) * head_dim * 4 if tap_mode == 3 else h * head_dim * 4
                )
                for d in range(head_dim):
                    var toff = t_base + d * 4
                    var xv = x_row.unsafe_load(d)
                    var acc = (
                        r0.unsafe_load(d) * taps.unsafe_load(toff + 0)
                        + r1.unsafe_load(d) * taps.unsafe_load(toff + 1)
                        + r2.unsafe_load(d) * taps.unsafe_load(toff + 2)
                        + xv * taps.unsafe_load(toff + 3)
                    )
                    if has_bias:
                        acc += b_row.unsafe_load(d)
                    if has_res:
                        acc += res_row.unsafe_load(d)
                    y_row.unsafe_store(d, acc)
                    r_cur.unsafe_store(d, xv)

    if do_update and advance_ring_pos_i32 != Int32(0):
        ring_pos.unsafe_store(0, pos0 + Int64(m_tokens))

    dealloc(local_ring_alloc^)
    return Int32(0)


# 2. Inkling-2-Mini Pure-CPU SIMD Attention (M=1..8)

@always_inline
def _kv_load_slot_f32[m_dst: MutOrigin](
    cache_addr: Int,
    scales_addr: Int,
    kv_slot: Int,
    head_dim: Int,
    padded_dim: Int,
    kv_mode: Int,
    dst: Pointer[Float32, m_dst],
):
    if kv_mode == 0:
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=cache_addr).unsafe_offset(
            kv_slot * head_dim
        )
        var d = 0
        while d + 8 <= head_dim:
            dst.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
            d += 8
        while d < head_dim:
            dst.unsafe_store(d, src.unsafe_load(d))
            d += 1
    elif kv_mode == 1:
        var src = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=cache_addr).unsafe_offset(
            kv_slot * head_dim
        )
        var d = 0
        while d + 8 <= head_dim:
            dst.unsafe_store[width=8](d, src.unsafe_load[width=8](d).cast[DType.float32]())
            d += 8
        while d < head_dim:
            dst.unsafe_store(d, src.unsafe_load(d).cast[DType.float32]())
            d += 1
    elif kv_mode == 2:
        var src = Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=cache_addr).unsafe_offset(
            kv_slot * head_dim
        )
        var d = 0
        while d + 8 <= head_dim:
            dst.unsafe_store[width=8](d, _bf16_to_f32[8](src.unsafe_load[width=8](d)))
            d += 8
        while d < head_dim:
            var v = SIMD[DType.uint16, 1](src.unsafe_load(d))
            dst.unsafe_store(d, _bf16_to_f32[1](v)[0])
            d += 1
    else:
        # 4-bit R4KV packed [slot, padded_dim // 2] + FP16 scales [slot, padded_dim // 32].
        var bpt = padded_dim >> 1
        var n_groups = padded_dim >> 5
        var packed = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=cache_addr).unsafe_offset(
            kv_slot * bpt
        )
        var scales = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=scales_addr).unsafe_offset(
            kv_slot * n_groups
        )
        comptime MASK_LO = SIMD[DType.uint8, 8](0x0F)
        comptime BIAS_8 = SIMD[DType.int32, 8](8)
        for g in range(n_groups):
            var sc = SIMD[DType.float32, 8](scales.unsafe_load(g).cast[DType.float32]())
            var p_off = g << 4
            var d_off = g << 5
            for half_i in range(2):
                var raw = packed.unsafe_load[width=8](p_off + half_i * 8)
                var ev = ((raw & MASK_LO).cast[DType.int32]() - BIAS_8).cast[DType.float32]() * sc
                var od = ((raw >> UInt8(4)).cast[DType.int32]() - BIAS_8).cast[DType.float32]() * sc
                var out0 = SIMD[DType.float32, 8](ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3])
                var out1 = SIMD[DType.float32, 8](ev[4], od[4], ev[5], od[5], ev[6], od[6], ev[7], od[7])
                dst.unsafe_store[width=8](d_off + half_i * 16 + 0, out0)
                dst.unsafe_store[width=8](d_off + half_i * 16 + 8, out1)
        fwht_block_inplace(dst, padded_dim)


@always_inline
def _kv_store_slot_f32[o_src: Origin](
    src: Pointer[Float32, o_src],
    cache_addr: Int,
    scales_addr: Int,
    kv_slot: Int,
    head_dim: Int,
    padded_dim: Int,
    kv_mode: Int,
):
    if kv_mode == 0:
        var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=cache_addr).unsafe_offset(
            kv_slot * head_dim
        )
        var d = 0
        while d + 8 <= head_dim:
            dst.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
            d += 8
        while d < head_dim:
            dst.unsafe_store(d, src.unsafe_load(d))
            d += 1
    elif kv_mode == 1:
        var dst = Pointer[Float16, MutAnyOrigin](unsafe_from_address=cache_addr).unsafe_offset(
            kv_slot * head_dim
        )
        var d = 0
        while d + 8 <= head_dim:
            dst.unsafe_store[width=8](d, src.unsafe_load[width=8](d).cast[DType.float16]())
            d += 8
        while d < head_dim:
            dst.unsafe_store(d, src.unsafe_load(d).cast[DType.float16]())
            d += 1
    elif kv_mode == 2:
        var dst = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=cache_addr).unsafe_offset(
            kv_slot * head_dim
        )
        var d = 0
        while d + 8 <= head_dim:
            dst.unsafe_store[width=8](d, _f32_to_bf16_rne[8](src.unsafe_load[width=8](d)))
            d += 8
        while d < head_dim:
            var v = SIMD[DType.float32, 1](src.unsafe_load(d))
            dst.unsafe_store(d, _f32_to_bf16_rne[1](v)[0])
            d += 1
    else:
        var tmp = stack_allocation[_INK_MAX_DIM, Float32]()
        var d = 0
        while d < head_dim:
            tmp.unsafe_store(d, src.unsafe_load(d))
            d += 1
        while d < padded_dim:
            tmp.unsafe_store(d, Float32(0.0))
            d += 1
        fwht_block_inplace(tmp, padded_dim)
        var bpt = padded_dim >> 1
        var n_groups = padded_dim >> 5
        var tmp_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(tmp))
        r4_quantize_pack_4b[DType.float16](
            tmp_immut,
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=cache_addr).unsafe_offset(kv_slot * bpt),
            Pointer[Float16, MutAnyOrigin](unsafe_from_address=scales_addr).unsafe_offset(kv_slot * n_groups),
            padded_dim,
        )


@fieldwise_init
struct _InklingAttnTask(ParallelRangeTask):
    var q_addr: Int
    var k_cache_addr: Int
    var k_scales_addr: Int
    var v_cache_addr: Int
    var v_scales_addr: Int
    var q_rel_addr: Int
    var rel_table_addr: Int
    var sink_logit_addr: Int
    var attn_gate_addr: Int
    var out_addr: Int
    var m_tokens: Int
    var h_q: Int
    var h_kv: Int
    var head_dim: Int
    var padded_dim: Int
    var d_rel: Int
    var pos_start: Int
    var max_seq: Int
    var sliding_window: Int
    var rel_extent: Int
    var rel_heads: Int
    var kv_mode: Int
    var attn_scale: Float32
    var rel_scale: Float32
    var qk_l2_clip: Float32
    var rel_l2_clip: Float32
    var v_norm_eps: Float32
    var log_scale_n_floor: Int
    var log_scale_alpha: Float32

    def run(self, qh_start: Int, qh_end: Int):
        var q_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.q_addr)
        var out_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.out_addr)
        var has_rel = self.q_rel_addr != 0 and self.rel_table_addr != 0 and self.d_rel > 0 and self.rel_extent > 0
        var has_sink = self.sink_logit_addr != 0
        var has_gate = self.attn_gate_addr != 0
        var q_rel_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.q_rel_addr)
        var rel_tbl_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.rel_table_addr)
        var sink_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.sink_logit_addr)
        var gate_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.attn_gate_addr)

        var gqa = self.h_q // self.h_kv
        var d_dim = self.head_dim
        var m = self.m_tokens

        var q_buf_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m * d_dim))
        var acc_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m * d_dim))
        var q_rel_buf = stack_allocation[_INK_MAX_M * _INK_MAX_REL_DIM, Float32]()
        var rv_buf = stack_allocation[_INK_MAX_REL_DIM, Float32]()
        var k_buf = stack_allocation[_INK_MAX_DIM, Float32]()
        var v_buf = stack_allocation[_INK_MAX_DIM, Float32]()
        var m_max = stack_allocation[_INK_MAX_M, Float32]()
        var l_sum = stack_allocation[_INK_MAX_M, Float32]()
        var seen = stack_allocation[_INK_MAX_M, UInt8]()
        var eff_scales = stack_allocation[_INK_MAX_M, Float32]()
        var eff_rel_scales = stack_allocation[_INK_MAX_M, Float32]()
        var t_mins = stack_allocation[_INK_MAX_M, Int]()

        var q_buf = q_buf_alloc.unsafe_ptr()
        var acc_buf = acc_alloc.unsafe_ptr()

        var t_global_min = self.pos_start + m
        for mt in range(m):
            var seq_len_t = self.pos_start + mt + 1
            var t_min = 0
            if self.sliding_window > 0 and seq_len_t > self.sliding_window:
                t_min = seq_len_t - self.sliding_window
            t_mins.unsafe_store(mt, t_min)
            if t_min < t_global_min:
                t_global_min = t_min

            var es = self.attn_scale
            if (
                self.log_scale_alpha != Float32(0.0)
                and self.log_scale_n_floor > 0
                and seq_len_t > self.log_scale_n_floor
            ):
                es = self.attn_scale * (
                    Float32(1.0)
                    + self.log_scale_alpha * log(Float32(seq_len_t) / Float32(self.log_scale_n_floor))
                )
            eff_scales.unsafe_store(mt, es)
            eff_rel_scales.unsafe_store(mt, self.rel_scale if self.rel_scale >= Float32(0.0) else es)

        var t_global_end = self.pos_start + m

        for qh in range(qh_start, qh_end):
            var kvh = qh // gqa
            var kv_base = kvh * self.max_seq
            var rel_head_off = 0
            if has_rel:
                if self.rel_heads == self.h_q:
                    rel_head_off = qh * self.rel_extent * self.d_rel
                elif self.rel_heads == self.h_kv and self.rel_heads > 1:
                    rel_head_off = kvh * self.rel_extent * self.d_rel

            for mt in range(m):
                var q_src = q_ptr.unsafe_offset((mt * self.h_q + qh) * d_dim)
                var q_dst = q_buf.unsafe_offset(mt * d_dim)
                var a_dst = acc_buf.unsafe_offset(mt * d_dim)
                var d = 0
                while d + 8 <= d_dim:
                    q_dst.unsafe_store[width=8](d, q_src.unsafe_load[width=8](d))
                    a_dst.unsafe_store[width=8](d, SIMD[DType.float32, 8](0.0))
                    d += 8
                while d < d_dim:
                    q_dst.unsafe_store(d, q_src.unsafe_load(d))
                    a_dst.unsafe_store(d, Float32(0.0))
                    d += 1
                _l2_clip_inplace(q_dst, d_dim, self.qk_l2_clip)

                if has_rel:
                    var qr_src = q_rel_ptr.unsafe_offset((mt * self.h_q + qh) * self.d_rel)
                    var qr_dst = q_rel_buf.unsafe_offset(mt * self.d_rel)
                    for rd in range(self.d_rel):
                        qr_dst.unsafe_store(rd, qr_src.unsafe_load(rd))
                    _l2_clip_inplace(qr_dst, self.d_rel, self.rel_l2_clip)

                if has_sink:
                    m_max.unsafe_store(mt, sink_ptr.unsafe_load(qh))
                    l_sum.unsafe_store(mt, Float32(1.0))
                    seen.unsafe_store(mt, UInt8(1))
                else:
                    m_max.unsafe_store(mt, Float32(-1e30))
                    l_sum.unsafe_store(mt, Float32(0.0))
                    seen.unsafe_store(mt, UInt8(0))

            for t in range(t_global_min, t_global_end):
                var slot_pos = t if t < self.max_seq else (t % self.max_seq)
                var kv_slot = kv_base + slot_pos

                _kv_load_slot_f32(
                    self.k_cache_addr, self.k_scales_addr, kv_slot, d_dim, self.padded_dim, self.kv_mode, k_buf
                )
                _kv_load_slot_f32(
                    self.v_cache_addr, self.v_scales_addr, kv_slot, d_dim, self.padded_dim, self.kv_mode, v_buf
                )
                _l2_clip_inplace(k_buf, d_dim, self.qk_l2_clip)
                _scaleless_rmsnorm_inplace(v_buf, d_dim, self.v_norm_eps)

                for mt in range(m):
                    var q_pos = self.pos_start + mt
                    if t < t_mins.unsafe_load(mt) or t > q_pos:
                        continue
                    var dot = _dot_f32_simd(q_buf.unsafe_offset(mt * d_dim), k_buf, d_dim)
                    var score = dot * eff_scales.unsafe_load(mt)

                    if has_rel:
                        var dist = q_pos - t
                        if dist < 0:
                            dist = 0
                        elif dist >= self.rel_extent:
                            dist = self.rel_extent - 1
                        var r_src = rel_tbl_ptr.unsafe_offset(rel_head_off + dist * self.d_rel)
                        for rd in range(self.d_rel):
                            rv_buf.unsafe_store(rd, r_src.unsafe_load(rd))
                        _l2_clip_inplace(rv_buf, self.d_rel, self.rel_l2_clip)
                        var rdot = _dot_f32_simd(q_rel_buf.unsafe_offset(mt * self.d_rel), rv_buf, self.d_rel)
                        score += rdot * eff_rel_scales.unsafe_load(mt)

                    var m_cur = m_max.unsafe_load(mt)
                    var l_cur = l_sum.unsafe_load(mt)
                    var is_first = seen.unsafe_load(mt) == UInt8(0)
                    var a_row = acc_buf.unsafe_offset(mt * d_dim)

                    if is_first or score > m_cur:
                        var alpha = Float32(0.0) if is_first else exp(m_cur - score)
                        m_max.unsafe_store(mt, score)
                        l_sum.unsafe_store(mt, l_cur * alpha + Float32(1.0))
                        seen.unsafe_store(mt, UInt8(1))
                        var va = SIMD[DType.float32, 8](alpha)
                        var d = 0
                        while d + 8 <= d_dim:
                            a_row.unsafe_store[width=8](
                                d, a_row.unsafe_load[width=8](d) * va + v_buf.unsafe_load[width=8](d)
                            )
                            d += 8
                        while d < d_dim:
                            a_row.unsafe_store(d, a_row.unsafe_load(d) * alpha + v_buf.unsafe_load(d))
                            d += 1
                    else:
                        var w = exp(score - m_cur)
                        l_sum.unsafe_store(mt, l_cur + w)
                        var vw = SIMD[DType.float32, 8](w)
                        var d = 0
                        while d + 8 <= d_dim:
                            a_row.unsafe_store[width=8](
                                d, a_row.unsafe_load[width=8](d) + v_buf.unsafe_load[width=8](d) * vw
                            )
                            d += 8
                        while d < d_dim:
                            a_row.unsafe_store(d, a_row.unsafe_load(d) + v_buf.unsafe_load(d) * w)
                            d += 1

            for mt in range(m):
                var l_val = l_sum.unsafe_load(mt)
                var inv_l = Float32(1.0) / (l_val if l_val > Float32(1e-12) else Float32(1e-12))
                var vi = SIMD[DType.float32, 8](inv_l)
                var v_one = SIMD[DType.float32, 8](1.0)
                var a_row = acc_buf.unsafe_offset(mt * d_dim)
                var y_row = out_ptr.unsafe_offset((mt * self.h_q + qh) * d_dim)
                if has_gate:
                    var g_row = gate_ptr.unsafe_offset((mt * self.h_q + qh) * d_dim)
                    var d = 0
                    while d + 8 <= d_dim:
                        var gv = g_row.unsafe_load[width=8](d)
                        var sig = v_one / (v_one + exp(-gv))
                        y_row.unsafe_store[width=8](d, a_row.unsafe_load[width=8](d) * vi * sig)
                        d += 8
                    while d < d_dim:
                        var gv = g_row.unsafe_load(d)
                        var sig = Float32(1.0) / (Float32(1.0) + exp(-gv))
                        y_row.unsafe_store(d, a_row.unsafe_load(d) * inv_l * sig)
                        d += 1
                else:
                    var d = 0
                    while d + 8 <= d_dim:
                        y_row.unsafe_store[width=8](d, a_row.unsafe_load[width=8](d) * vi)
                        d += 8
                    while d < d_dim:
                        y_row.unsafe_store(d, a_row.unsafe_load(d) * inv_l)
                        d += 1

        dealloc(acc_alloc^)
        dealloc(q_buf_alloc^)


def cpu_inkling_attn_m_impl(
    q_in: Pointer[Float32, ImmutAnyOrigin],
    k_cache_addr: Int,
    k_scales_addr: Int,
    v_cache_addr: Int,
    v_scales_addr: Int,
    q_rel_addr: Int,
    rel_table_addr: Int,
    sink_logit_addr: Int,
    attn_gate_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    m_tokens_i32: Int32,
    h_q_i32: Int32,
    h_kv_i32: Int32,
    head_dim_i32: Int32,
    d_rel_i32: Int32,
    pos_start_i32: Int32,
    max_seq_i32: Int32,
    sliding_window_i32: Int32,
    rel_extent_i32: Int32,
    rel_heads_i32: Int32,
    kv_mode_i32: Int32,
    attn_scale: Float32,
    rel_scale: Float32,
    qk_l2_clip: Float32,
    rel_l2_clip: Float32,
    v_norm_eps: Float32,
    log_scale_n_floor_i32: Int32,
    log_scale_alpha: Float32,
    n_threads_i32: Int32,
) -> Int32:
    """Pure-CPU SIMD Inkling-2-Mini attention (M=1..8) with rel-bias, L2 clips, V-norm, sink, gate, and log scaling."""
    var m_tokens = Int(m_tokens_i32)
    var h_q = Int(h_q_i32)
    var h_kv = Int(h_kv_i32)
    var head_dim = Int(head_dim_i32)
    var d_rel = Int(d_rel_i32)
    var pos_start = Int(pos_start_i32)
    var max_seq = Int(max_seq_i32)
    var kv_mode = Int(kv_mode_i32)

    if (
        m_tokens <= 0
        or m_tokens > _INK_MAX_M
        or h_q <= 0
        or h_kv <= 0
        or (h_q % h_kv) != 0
        or head_dim <= 0
        or head_dim > _INK_MAX_DIM
        or d_rel < 0
        or d_rel > _INK_MAX_REL_DIM
        or pos_start < 0
        or max_seq <= 0
    ):
        return Int32(-1)
    if Int(q_in) == 0 or k_cache_addr == 0 or v_cache_addr == 0 or Int(out_f32) == 0:
        return Int32(-2)
    if kv_mode == 4 and (k_scales_addr == 0 or v_scales_addr == 0):
        return Int32(-2)

    var padded_dim = _next_pow2_min64(head_dim)
    if padded_dim > _INK_MAX_DIM:
        return Int32(-1)
    var eff_attn_scale = attn_scale if attn_scale > Float32(0.0) else (Float32(1.0) / sqrt(Float32(head_dim)))

    var task = _InklingAttnTask(
        Int(q_in),
        k_cache_addr,
        k_scales_addr,
        v_cache_addr,
        v_scales_addr,
        q_rel_addr,
        rel_table_addr,
        sink_logit_addr,
        attn_gate_addr,
        Int(out_f32),
        m_tokens,
        h_q,
        h_kv,
        head_dim,
        padded_dim,
        d_rel,
        pos_start,
        max_seq,
        Int(sliding_window_i32),
        Int(rel_extent_i32),
        Int(rel_heads_i32),
        kv_mode,
        eff_attn_scale,
        rel_scale,
        qk_l2_clip,
        rel_l2_clip,
        v_norm_eps,
        Int(log_scale_n_floor_i32),
        log_scale_alpha,
    )

    var eff_t = Int(n_threads_i32) if Int(n_threads_i32) > 0 else default_num_threads()
    var pool_ptr = hrq_get_pool_ptr(eff_t) if eff_t > 1 else 0
    if pool_ptr != 0 and eff_t > 1 and h_q >= 2:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        pool[].parallel_for_steal(h_q, 1, task, max_threads=eff_t, min_items=2)
    else:
        task.run(0, h_q)

    return Int32(0)


# 3. Inkling-2-Mini 6-Layer Block Attention Residual + Rank-64 Cross-Pass Controller

def cpu_inkling_loop_ctrl_impl(
    x_in_addr: Int,
    depth_hist_addr: Int,
    q_proj_addr: Int,
    key_norm_w_addr: Int,
    m_in_addr: Int,
    w_f_down_addr: Int,
    w_f_up_addr: Int,
    w_g_down_addr: Int,
    w_g_up_addr: Int,
    b_f_down_addr: Int,
    b_f_up_addr: Int,
    b_g_down_addr: Int,
    b_g_up_addr: Int,
    out_norm_w_addr: Int,
    x_eff_out_addr: Int,
    y_ctrl_out_addr: Int,
    y_norm_out_addr: Int,
    m_tokens_i32: Int32,
    k_hist_i32: Int32,
    n_ctrl_i32: Int32,
    rank_r_i32: Int32,
    hidden_dim_i32: Int32,
    concat_xm_i32: Int32,
    attn_scale: Float32,
    rms_eps: Float32,
) -> Int32:
    """Exact FP32 6-layer Block Attention Residual and rank-R cross-pass controllers."""
    var m_tokens = Int(m_tokens_i32)
    var k_hist = Int(k_hist_i32)
    var n_ctrl = Int(n_ctrl_i32)
    var rank_r = Int(rank_r_i32)
    var d = Int(hidden_dim_i32)
    var concat_xm = concat_xm_i32 != Int32(0)

    if m_tokens <= 0 or d <= 0 or k_hist < 0 or n_ctrl < 0 or rank_r < 0:
        return Int32(-1)
    var use_hist = depth_hist_addr != 0 and k_hist > 0 and q_proj_addr != 0
    if not use_hist and x_in_addr == 0:
        return Int32(-2)
    if n_ctrl > 0:
        if (
            m_in_addr == 0
            or w_f_down_addr == 0
            or w_f_up_addr == 0
            or w_g_down_addr == 0
            or w_g_up_addr == 0
            or y_ctrl_out_addr == 0
            or rank_r <= 0
        ):
            return Int32(-2)

    var x_eff_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * d))
    var x_eff = x_eff_alloc.unsafe_ptr()

    # Stage A: 6-layer Block Attention Residual or direct x_in copy.
    if use_hist:
        var hist_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=depth_hist_addr)
        var q_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=q_proj_addr)
        var has_knw = key_norm_w_addr != 0
        var knw_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=key_norm_w_addr)
        var scale = attn_scale if attn_scale > Float32(0.0) else (Float32(1.0) / sqrt(Float32(d)))
        var inv_d = Float32(1.0) / Float32(d)

        var logits_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=k_hist))
        var logits = logits_alloc.unsafe_ptr()

        for m in range(m_tokens):
            var max_l = Float32(-1e30)
            for k in range(k_hist):
                var h_row = hist_ptr.unsafe_offset((m * k_hist + k) * d)
                var ss_v = SIMD[DType.float32, 8](0.0)
                var i = 0
                while i + 8 <= d:
                    var xv = h_row.unsafe_load[width=8](i)
                    ss_v += xv * xv
                    i += 8
                var ss = ss_v.reduce_add()
                while i < d:
                    var xv = h_row.unsafe_load(i)
                    ss += xv * xv
                    i += 1
                var rstd = Float32(1.0) / sqrt(ss * inv_d + rms_eps)

                var dot_v = SIMD[DType.float32, 8](0.0)
                var vr = SIMD[DType.float32, 8](rstd)
                i = 0
                if has_knw:
                    while i + 8 <= d:
                        var kn = h_row.unsafe_load[width=8](i) * vr * knw_ptr.unsafe_load[width=8](i)
                        dot_v += kn * q_ptr.unsafe_load[width=8](i)
                        i += 8
                    var dot = dot_v.reduce_add()
                    while i < d:
                        dot += h_row.unsafe_load(i) * rstd * knw_ptr.unsafe_load(i) * q_ptr.unsafe_load(i)
                        i += 1
                    var sc = dot * scale
                    logits.unsafe_store(k, sc)
                    if sc > max_l:
                        max_l = sc
                else:
                    while i + 8 <= d:
                        var kn = h_row.unsafe_load[width=8](i) * vr
                        dot_v += kn * q_ptr.unsafe_load[width=8](i)
                        i += 8
                    var dot = dot_v.reduce_add()
                    while i < d:
                        dot += h_row.unsafe_load(i) * rstd * q_ptr.unsafe_load(i)
                        i += 1
                    var sc = dot * scale
                    logits.unsafe_store(k, sc)
                    if sc > max_l:
                        max_l = sc

            var sum_e = Float32(0.0)
            for k in range(k_hist):
                var e = exp(logits.unsafe_load(k) - max_l)
                logits.unsafe_store(k, e)
                sum_e += e
            var inv_e = Float32(1.0) / (sum_e if sum_e > Float32(1e-12) else Float32(1e-12))

            var dst = x_eff.unsafe_offset(m * d)
            var i = 0
            while i + 8 <= d:
                dst.unsafe_store[width=8](i, SIMD[DType.float32, 8](0.0))
                i += 8
            while i < d:
                dst.unsafe_store(i, Float32(0.0))
                i += 1

            for k in range(k_hist):
                var wk = logits.unsafe_load(k) * inv_e
                var vwk = SIMD[DType.float32, 8](wk)
                var h_row = hist_ptr.unsafe_offset((m * k_hist + k) * d)
                i = 0
                while i + 8 <= d:
                    dst.unsafe_store[width=8](
                        i, dst.unsafe_load[width=8](i) + h_row.unsafe_load[width=8](i) * vwk
                    )
                    i += 8
                while i < d:
                    dst.unsafe_store(i, dst.unsafe_load(i) + h_row.unsafe_load(i) * wk)
                    i += 1

        dealloc(logits_alloc^)
    else:
        var x_src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=x_in_addr)
        var tot = m_tokens * d
        var i = 0
        while i + 8 <= tot:
            x_eff.unsafe_store[width=8](i, x_src.unsafe_load[width=8](i))
            i += 8
        while i < tot:
            x_eff.unsafe_store(i, x_src.unsafe_load(i))
            i += 1

    if x_eff_out_addr != 0:
        var x_eff_out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=x_eff_out_addr)
        var tot = m_tokens * d
        var i = 0
        while i + 8 <= tot:
            x_eff_out.unsafe_store[width=8](i, x_eff.unsafe_load[width=8](i))
            i += 8
        while i < tot:
            x_eff_out.unsafe_store(i, x_eff.unsafe_load(i))
            i += 1

    # Stage B: Rank-R cross-pass controllers in exact FP32.
    if n_ctrl > 0:
        var d_in = 2 * d if concat_xm else d
        var m_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=m_in_addr)
        var wfd = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=w_f_down_addr)
        var wfu = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=w_f_up_addr)
        var wgd = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=w_g_down_addr)
        var wgu = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=w_g_up_addr)
        var y_ctrl = Pointer[Float32, MutAnyOrigin](unsafe_from_address=y_ctrl_out_addr)

        var inp_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=d_in))
        var uf_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=rank_r))
        var ug_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=rank_r))
        var f_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=d))
        var g_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=d))
        var inp_buf = inp_alloc.unsafe_ptr()
        var uf_buf = uf_alloc.unsafe_ptr()
        var ug_buf = ug_alloc.unsafe_ptr()
        var f_buf = f_alloc.unsafe_ptr()
        var g_buf = g_alloc.unsafe_ptr()

        for m in range(m_tokens):
            var xm = x_eff.unsafe_offset(m * d)
            for c in range(n_ctrl):
                var mm = m_ptr.unsafe_offset((m * n_ctrl + c) * d)
                var i = 0
                while i + 8 <= d:
                    inp_buf.unsafe_store[width=8](i, xm.unsafe_load[width=8](i))
                    i += 8
                while i < d:
                    inp_buf.unsafe_store(i, xm.unsafe_load(i))
                    i += 1
                if concat_xm:
                    i = 0
                    while i + 8 <= d:
                        inp_buf.unsafe_store[width=8](d + i, mm.unsafe_load[width=8](i))
                        i += 8
                    while i < d:
                        inp_buf.unsafe_store(d + i, mm.unsafe_load(i))
                        i += 1

                var wfd_c = wfd.unsafe_offset(c * rank_r * d_in)
                var wgd_c = wgd.unsafe_offset(c * rank_r * d_in)
                var wfu_c = wfu.unsafe_offset(c * rank_r * d)
                var wgu_c = wgu.unsafe_offset(c * rank_r * d)

                for r in range(rank_r):
                    var s_f = _dot_f32_simd(inp_buf, wfd_c.unsafe_offset(r * d_in), d_in)
                    var s_g = _dot_f32_simd(inp_buf, wgd_c.unsafe_offset(r * d_in), d_in)
                    if b_f_down_addr != 0:
                        s_f += Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=b_f_down_addr).unsafe_load(
                            c * rank_r + r
                        )
                    if b_g_down_addr != 0:
                        s_g += Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=b_g_down_addr).unsafe_load(
                            c * rank_r + r
                        )
                    uf_buf.unsafe_store(r, s_f)
                    ug_buf.unsafe_store(r, s_g)

                # Initialize f_buf and g_buf with biases (or 0).
                if b_f_up_addr != 0:
                    var bfu_c = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=b_f_up_addr).unsafe_offset(c * d)
                    i = 0
                    while i + 8 <= d:
                        f_buf.unsafe_store[width=8](i, bfu_c.unsafe_load[width=8](i))
                        i += 8
                    while i < d:
                        f_buf.unsafe_store(i, bfu_c.unsafe_load(i))
                        i += 1
                else:
                    i = 0
                    while i + 8 <= d:
                        f_buf.unsafe_store[width=8](i, SIMD[DType.float32, 8](0.0))
                        i += 8
                    while i < d:
                        f_buf.unsafe_store(i, Float32(0.0))
                        i += 1

                if b_g_up_addr != 0:
                    var bgu_c = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=b_g_up_addr).unsafe_offset(c * d)
                    i = 0
                    while i + 8 <= d:
                        g_buf.unsafe_store[width=8](i, bgu_c.unsafe_load[width=8](i))
                        i += 8
                    while i < d:
                        g_buf.unsafe_store(i, bgu_c.unsafe_load(i))
                        i += 1
                else:
                    i = 0
                    while i + 8 <= d:
                        g_buf.unsafe_store[width=8](i, SIMD[DType.float32, 8](0.0))
                        i += 8
                    while i < d:
                        g_buf.unsafe_store(i, Float32(0.0))
                        i += 1

                for r in range(rank_r):
                    var ufv = SIMD[DType.float32, 8](uf_buf.unsafe_load(r))
                    var ugv = SIMD[DType.float32, 8](ug_buf.unsafe_load(r))
                    var ufs = uf_buf.unsafe_load(r)
                    var ugs = ug_buf.unsafe_load(r)
                    var wf_r = wfu_c.unsafe_offset(r * d)
                    var wg_r = wgu_c.unsafe_offset(r * d)
                    i = 0
                    while i + 8 <= d:
                        f_buf.unsafe_store[width=8](
                            i, f_buf.unsafe_load[width=8](i) + ufv * wf_r.unsafe_load[width=8](i)
                        )
                        g_buf.unsafe_store[width=8](
                            i, g_buf.unsafe_load[width=8](i) + ugv * wg_r.unsafe_load[width=8](i)
                        )
                        i += 8
                    while i < d:
                        f_buf.unsafe_store(i, f_buf.unsafe_load(i) + ufs * wf_r.unsafe_load(i))
                        g_buf.unsafe_store(i, g_buf.unsafe_load(i) + ugs * wg_r.unsafe_load(i))
                        i += 1

                # Recurrence: (1 - tanh(f)) * x_eff + tanh(g) * m_in in exact FP32.
                var y_row = y_ctrl.unsafe_offset((m * n_ctrl + c) * d)
                var v_one = SIMD[DType.float32, 8](1.0)
                i = 0
                while i + 8 <= d:
                    var tf = _tanh_8(f_buf.unsafe_load[width=8](i))
                    var tg = _tanh_8(g_buf.unsafe_load[width=8](i))
                    var tx = (v_one - tf) * xm.unsafe_load[width=8](i)
                    var tm = tg * mm.unsafe_load[width=8](i)
                    y_row.unsafe_store[width=8](i, tx + tm)
                    i += 8
                while i < d:
                    var tf = _tanh_scalar(f_buf.unsafe_load(i))
                    var tg = _tanh_scalar(g_buf.unsafe_load(i))
                    var tx = (Float32(1.0) - tf) * xm.unsafe_load(i)
                    var tm = tg * mm.unsafe_load(i)
                    y_row.unsafe_store(i, tx + tm)
                    i += 1

                if out_norm_w_addr != 0 and y_norm_out_addr != 0:
                    var nw_c = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=out_norm_w_addr).unsafe_offset(c * d)
                    var yn_row = Pointer[Float32, MutAnyOrigin](unsafe_from_address=y_norm_out_addr).unsafe_offset(
                        (m * n_ctrl + c) * d
                    )
                    cpu_rmsnorm_f32_fast(
                        Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(y_row)),
                        nw_c,
                        yn_row,
                        1,
                        d,
                        rms_eps,
                        Float32(0.0),
                    )

        dealloc(g_alloc^)
        dealloc(f_alloc^)
        dealloc(ug_alloc^)
        dealloc(uf_alloc^)
        dealloc(inp_alloc^)
    elif out_norm_w_addr != 0 and y_norm_out_addr != 0:
        cpu_rmsnorm_f32_fast(
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(x_eff)),
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=out_norm_w_addr),
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=y_norm_out_addr),
            m_tokens,
            d,
            rms_eps,
            Float32(0.0),
        )

    dealloc(x_eff_alloc^)
    return Int32(0)


# 4. Pure-CPU SIMD Gated DeltaNet (GDN) Decode/Verify Step (M=1..8)

@fieldwise_init
struct _GdnHeadsTask(ParallelRangeTask):
    var qkv_addr: Int
    var z_addr: Int
    var a_addr: Int
    var b_addr: Int
    var a_log_addr: Int
    var dt_bias_addr: Int
    var norm_w_addr: Int
    var state_addr: Int
    var out_addr: Int
    var m_tokens: Int
    var num_k_heads: Int
    var num_v_heads: Int
    var head_k_dim: Int
    var head_v_dim: Int
    var state_is_bf16: Bool
    var update_state: Bool
    var norm_eps: Float32

    def run(self, hv_start: Int, hv_end: Int):
        var qkv_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.qkv_addr)
        var z_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.z_addr)
        var a_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.a_addr)
        var b_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.b_addr)
        var a_log_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.a_log_addr)
        var dt_bias_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.dt_bias_addr)
        var norm_w_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.norm_w_addr)
        var out_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.out_addr)

        var dk = self.head_k_dim
        var dv = self.head_v_dim
        var key_dim = self.num_k_heads * dk
        var val_dim = self.num_v_heads * dv
        var qkv_dim = 2 * key_dim + val_dim
        var rep = self.num_v_heads // self.num_k_heads
        var q_inv_sqrt = Float32(1.0) / sqrt(Float32(dk))
        var inv_dv = Float32(1.0) / Float32(dv)
        var s_elems = dk * dv

        var s_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=s_elems))
        var q_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=dk))
        var k_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=dk))
        var kv_mem_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=dv))
        var delta_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=dv))
        var o_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=dv))

        var s_buf = s_alloc.unsafe_ptr()
        var q_vec = q_alloc.unsafe_ptr()
        var k_vec = k_alloc.unsafe_ptr()
        var kv_mem = kv_mem_alloc.unsafe_ptr()
        var delta = delta_alloc.unsafe_ptr()
        var o_vec = o_alloc.unsafe_ptr()

        for hv in range(hv_start, hv_end):
            var hk = hv // rep
            var neg_exp_a = -exp(a_log_ptr.unsafe_load(hv))
            var dt_b = dt_bias_ptr.unsafe_load(hv)

            # Load recurrent state S[hv, dk, dv] into L1/L2 FP32 buffer.
            if self.state_is_bf16:
                var st_u16 = Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=self.state_addr).unsafe_offset(
                    hv * s_elems
                )
                var idx = 0
                while idx + 8 <= s_elems:
                    s_buf.unsafe_store[width=8](idx, _bf16_to_f32[8](st_u16.unsafe_load[width=8](idx)))
                    idx += 8
                while idx < s_elems:
                    var v = SIMD[DType.uint16, 1](st_u16.unsafe_load(idx))
                    s_buf.unsafe_store(idx, _bf16_to_f32[1](v)[0])
                    idx += 1
            else:
                var st_f32 = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.state_addr).unsafe_offset(
                    hv * s_elems
                )
                var idx = 0
                while idx + 8 <= s_elems:
                    s_buf.unsafe_store[width=8](idx, st_f32.unsafe_load[width=8](idx))
                    idx += 8
                while idx < s_elems:
                    s_buf.unsafe_store(idx, st_f32.unsafe_load(idx))
                    idx += 1

            for mt in range(self.m_tokens):
                var qkv_row = qkv_ptr.unsafe_offset(mt * qkv_dim)
                var q_src = qkv_row.unsafe_offset(hk * dk)
                var k_src = qkv_row.unsafe_offset(key_dim + hk * dk)
                var v_src = qkv_row.unsafe_offset(2 * key_dim + hv * dv)
                var z_src = z_ptr.unsafe_offset(mt * val_dim + hv * dv)

                # L2 normalize q (with dk^-0.5) and k.
                var qss_v = SIMD[DType.float32, 8](0.0)
                var kss_v = SIMD[DType.float32, 8](0.0)
                var i = 0
                while i + 8 <= dk:
                    var qv = q_src.unsafe_load[width=8](i)
                    var kv = k_src.unsafe_load[width=8](i)
                    qss_v += qv * qv
                    kss_v += kv * kv
                    i += 8
                var qss = qss_v.reduce_add()
                var kss = kss_v.reduce_add()
                while i < dk:
                    var qv = q_src.unsafe_load(i)
                    var kv = k_src.unsafe_load(i)
                    qss += qv * qv
                    kss += kv * kv
                    i += 1
                var q_sc = q_inv_sqrt / sqrt(qss + Float32(1e-6))
                var k_sc = Float32(1.0) / sqrt(kss + Float32(1e-6))
                var vq_sc = SIMD[DType.float32, 8](q_sc)
                var vk_sc = SIMD[DType.float32, 8](k_sc)
                i = 0
                while i + 8 <= dk:
                    q_vec.unsafe_store[width=8](i, q_src.unsafe_load[width=8](i) * vq_sc)
                    k_vec.unsafe_store[width=8](i, k_src.unsafe_load[width=8](i) * vk_sc)
                    i += 8
                while i < dk:
                    q_vec.unsafe_store(i, q_src.unsafe_load(i) * q_sc)
                    k_vec.unsafe_store(i, k_src.unsafe_load(i) * k_sc)
                    i += 1

                var x_a = a_ptr.unsafe_load(mt * self.num_v_heads + hv) + dt_b
                var sp = x_a if x_a > Float32(20.0) else log(Float32(1.0) + exp(x_a))
                var decay = exp(neg_exp_a * sp)
                var b_val = b_ptr.unsafe_load(mt * self.num_v_heads + hv)
                var beta = Float32(1.0) / (Float32(1.0) + exp(-b_val))

                # Zero kv_mem and o_vec.
                var j = 0
                while j + 8 <= dv:
                    kv_mem.unsafe_store[width=8](j, SIMD[DType.float32, 8](0.0))
                    o_vec.unsafe_store[width=8](j, SIMD[DType.float32, 8](0.0))
                    j += 8
                while j < dv:
                    kv_mem.unsafe_store(j, Float32(0.0))
                    o_vec.unsafe_store(j, Float32(0.0))
                    j += 1

                # Pass 1: S *= decay and kv_mem = S^T @ k.
                var v_dec = SIMD[DType.float32, 8](decay)
                for row in range(dk):
                    var s_row = s_buf.unsafe_offset(row * dv)
                    var kr = k_vec.unsafe_load(row)
                    var vkr = SIMD[DType.float32, 8](kr)
                    j = 0
                    while j + 8 <= dv:
                        var sv = s_row.unsafe_load[width=8](j) * v_dec
                        s_row.unsafe_store[width=8](j, sv)
                        kv_mem.unsafe_store[width=8](j, kv_mem.unsafe_load[width=8](j) + sv * vkr)
                        j += 8
                    while j < dv:
                        var sv = s_row.unsafe_load(j) * decay
                        s_row.unsafe_store(j, sv)
                        kv_mem.unsafe_store(j, kv_mem.unsafe_load(j) + sv * kr)
                        j += 1

                # delta = (v - kv_mem) * beta.
                var v_beta = SIMD[DType.float32, 8](beta)
                j = 0
                while j + 8 <= dv:
                    delta.unsafe_store[width=8](
                        j, (v_src.unsafe_load[width=8](j) - kv_mem.unsafe_load[width=8](j)) * v_beta
                    )
                    j += 8
                while j < dv:
                    delta.unsafe_store(j, (v_src.unsafe_load(j) - kv_mem.unsafe_load(j)) * beta)
                    j += 1

                # Pass 2: S += k outer delta; o = S^T @ q (with BF16 RNE rounding if state_is_bf16).
                for row in range(dk):
                    var s_row = s_buf.unsafe_offset(row * dv)
                    var kr = k_vec.unsafe_load(row)
                    var qr = q_vec.unsafe_load(row)
                    var vkr = SIMD[DType.float32, 8](kr)
                    var vqr = SIMD[DType.float32, 8](qr)
                    j = 0
                    while j + 8 <= dv:
                        var sn = s_row.unsafe_load[width=8](j) + vkr * delta.unsafe_load[width=8](j)
                        if self.state_is_bf16:
                            sn = _bf16_to_f32[8](_f32_to_bf16_rne[8](sn))
                        s_row.unsafe_store[width=8](j, sn)
                        o_vec.unsafe_store[width=8](j, o_vec.unsafe_load[width=8](j) + sn * vqr)
                        j += 8
                    while j < dv:
                        var sn = s_row.unsafe_load(j) + kr * delta.unsafe_load(j)
                        if self.state_is_bf16:
                            var tmp1 = SIMD[DType.float32, 1](sn)
                            sn = _bf16_to_f32[1](_f32_to_bf16_rne[1](tmp1))[0]
                        s_row.unsafe_store(j, sn)
                        o_vec.unsafe_store(j, o_vec.unsafe_load(j) + sn * qr)
                        j += 1

                # Gated RMSNorm: rms(o) * norm_w * silu(z).
                var oss_v = SIMD[DType.float32, 8](0.0)
                j = 0
                while j + 8 <= dv:
                    var ov = o_vec.unsafe_load[width=8](j)
                    oss_v += ov * ov
                    j += 8
                var oss = oss_v.reduce_add()
                while j < dv:
                    var ov = o_vec.unsafe_load(j)
                    oss += ov * ov
                    j += 1
                var rstd = Float32(1.0) / sqrt(oss * inv_dv + self.norm_eps)
                var vr = SIMD[DType.float32, 8](rstd)
                var v_one = SIMD[DType.float32, 8](1.0)
                var y_row = out_ptr.unsafe_offset(mt * val_dim + hv * dv)
                j = 0
                while j + 8 <= dv:
                    var zv = z_src.unsafe_load[width=8](j)
                    var z_silu = zv * (v_one / (v_one + exp(-zv)))
                    y_row.unsafe_store[width=8](
                        j, o_vec.unsafe_load[width=8](j) * vr * norm_w_ptr.unsafe_load[width=8](j) * z_silu
                    )
                    j += 8
                while j < dv:
                    var zv = z_src.unsafe_load(j)
                    var z_silu = zv * (Float32(1.0) / (Float32(1.0) + exp(-zv)))
                    y_row.unsafe_store(j, o_vec.unsafe_load(j) * rstd * norm_w_ptr.unsafe_load(j) * z_silu)
                    j += 1

            # Store updated recurrent state back if requested.
            if self.update_state:
                if self.state_is_bf16:
                    var st_u16 = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=self.state_addr).unsafe_offset(
                        hv * s_elems
                    )
                    var idx = 0
                    while idx + 8 <= s_elems:
                        st_u16.unsafe_store[width=8](idx, _f32_to_bf16_rne[8](s_buf.unsafe_load[width=8](idx)))
                        idx += 8
                    while idx < s_elems:
                        var v = SIMD[DType.float32, 1](s_buf.unsafe_load(idx))
                        st_u16.unsafe_store(idx, _f32_to_bf16_rne[1](v)[0])
                        idx += 1
                else:
                    var st_f32 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.state_addr).unsafe_offset(
                        hv * s_elems
                    )
                    var idx = 0
                    while idx + 8 <= s_elems:
                        st_f32.unsafe_store[width=8](idx, s_buf.unsafe_load[width=8](idx))
                        idx += 8
                    while idx < s_elems:
                        st_f32.unsafe_store(idx, s_buf.unsafe_load(idx))
                        idx += 1

        dealloc(o_alloc^)
        dealloc(delta_alloc^)
        dealloc(kv_mem_alloc^)
        dealloc(k_alloc^)
        dealloc(q_alloc^)
        dealloc(s_alloc^)


def cpu_gdn_step_m_impl(
    qkv_in: Pointer[Float32, ImmutAnyOrigin],
    z_in: Pointer[Float32, ImmutAnyOrigin],
    a_in: Pointer[Float32, ImmutAnyOrigin],
    b_in: Pointer[Float32, ImmutAnyOrigin],
    a_log: Pointer[Float32, ImmutAnyOrigin],
    dt_bias: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    state_addr: Int,
    conv_state_addr: Int,
    conv_w_addr: Int,
    conv_b_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    m_tokens_i32: Int32,
    num_k_heads_i32: Int32,
    num_v_heads_i32: Int32,
    head_k_dim_i32: Int32,
    head_v_dim_i32: Int32,
    conv_kernel_i32: Int32,
    conv_apply_silu_i32: Int32,
    state_is_bf16_i32: Int32,
    update_state_i32: Int32,
    norm_eps: Float32,
    n_threads_i32: Int32,
) -> Int32:
    """Pure-CPU SIMD Gated DeltaNet decode/verify (M=1..8) with BF16/FP32 state, causal conv1d, and gated RMSNorm."""
    var m_tokens = Int(m_tokens_i32)
    var num_k = Int(num_k_heads_i32)
    var num_v = Int(num_v_heads_i32)
    var dk = Int(head_k_dim_i32)
    var dv = Int(head_v_dim_i32)
    var conv_k = Int(conv_kernel_i32)
    if (
        m_tokens <= 0
        or m_tokens > _INK_MAX_M
        or num_k <= 0
        or num_v <= 0
        or (num_v % num_k) != 0
        or dk <= 0
        or dv <= 0
        or conv_k < 0
    ):
        return Int32(-1)
    if (
        Int(qkv_in) == 0
        or Int(z_in) == 0
        or Int(a_in) == 0
        or Int(b_in) == 0
        or Int(a_log) == 0
        or Int(dt_bias) == 0
        or Int(norm_w) == 0
        or state_addr == 0
        or Int(out_f32) == 0
    ):
        return Int32(-2)

    var qkv_dim = 2 * num_k * dk + num_v * dv
    var do_update = update_state_i32 != Int32(0)
    var do_conv = conv_w_addr != 0 and conv_k > 0
    var qkv_eff_addr = Int(qkv_in)

    var conv_out_alloc = alloc(
        Layout[Float32, alignment=ALIGN_64](count=(m_tokens * qkv_dim) if do_conv else 1)
    )
    if do_conv:
        var conv_out = conv_out_alloc.unsafe_ptr()
        var conv_w = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=conv_w_addr)
        var has_cb = conv_b_addr != 0
        var conv_b = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=conv_b_addr)
        var has_cs = conv_state_addr != 0 and conv_k > 1
        var conv_st = Pointer[Float32, MutAnyOrigin](unsafe_from_address=conv_state_addr)
        var hist_len = conv_k - 1
        var do_silu = conv_apply_silu_i32 != Int32(0)

        var win = stack_allocation[16, Float32]()
        if hist_len > 15:
            dealloc(conv_out_alloc^)
            return Int32(-1)

        for c in range(qkv_dim):
            for j in range(hist_len):
                win.unsafe_store(j, conv_st.unsafe_load(c * hist_len + j) if has_cs else Float32(0.0))
            var w_row = conv_w.unsafe_offset(c * conv_k)
            var b_val = conv_b.unsafe_load(c) if has_cb else Float32(0.0)

            for mt in range(m_tokens):
                var x_cur = qkv_in.unsafe_load(mt * qkv_dim + c)
                var val = b_val
                for j in range(hist_len):
                    val += win.unsafe_load(j) * w_row.unsafe_load(j)
                val += x_cur * w_row.unsafe_load(hist_len)
                if hist_len > 0:
                    for j in range(hist_len - 1):
                        win.unsafe_store(j, win.unsafe_load(j + 1))
                    win.unsafe_store(hist_len - 1, x_cur)
                if do_silu:
                    val = val / (Float32(1.0) + exp(-val))
                conv_out.unsafe_store(mt * qkv_dim + c, val)

            if do_update and has_cs:
                for j in range(hist_len):
                    conv_st.unsafe_store(c * hist_len + j, win.unsafe_load(j))

        qkv_eff_addr = Int(conv_out)

    var task = _GdnHeadsTask(
        qkv_eff_addr,
        Int(z_in),
        Int(a_in),
        Int(b_in),
        Int(a_log),
        Int(dt_bias),
        Int(norm_w),
        state_addr,
        Int(out_f32),
        m_tokens,
        num_k,
        num_v,
        dk,
        dv,
        state_is_bf16_i32 != Int32(0),
        do_update,
        norm_eps,
    )

    var eff_t = Int(n_threads_i32) if Int(n_threads_i32) > 0 else default_num_threads()
    var pool_ptr = hrq_get_pool_ptr(eff_t) if eff_t > 1 else 0
    if pool_ptr != 0 and eff_t > 1 and num_v >= 2:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        pool[].parallel_for_steal(num_v, 1, task, max_threads=eff_t, min_items=2)
    else:
        task.run(0, num_v)

    dealloc(conv_out_alloc^)
    return Int32(0)


# 5. Pure-CPU SIMD Router + Grouped Expert-Centric Decode-Once MoE FFN (M=1..8)

def cpu_moe_route_and_ffn_m_impl(
    x_in: Pointer[Float32, ImmutAnyOrigin],
    router_logits_addr: Int,
    router_w_addr: Int,
    router_bias_addr: Int,
    gate_up_ptrs_addr: Int,
    gate_up_sc_addr: Int,
    down_ptrs_addr: Int,
    down_sc_addr: Int,
    signs_in_addr: Int,
    down_signs_addr: Int,
    shared_gu_ptr_addr: Int,
    shared_gu_sc_addr: Int,
    shared_down_ptr_addr: Int,
    shared_down_sc_addr: Int,
    shared_signs_in_addr: Int,
    shared_down_signs_addr: Int,
    shared_gate_w_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    topk_ids_out_addr: Int,
    topk_w_out_addr: Int,
    m_tokens_i32: Int32,
    hidden_size_i32: Int32,
    inter_size_i32: Int32,
    shared_inter_size_i32: Int32,
    n_experts_i32: Int32,
    top_k_i32: Int32,
    routing_mode_i32: Int32,
    renorm_i32: Int32,
    route_scale: Float32,
    hrq_fmt_i32: Int32,
    act_kind_i32: Int32,
    gate_cap: Float32,
    up_cap: Float32,
    n_threads_i32: Int32,
) -> Int32:
    """SIMD router (softmax or sigmoid+bias+route_scale) + grouped decode-once MoE FFN with PSR ascending-ID sum."""
    var m_tokens = Int(m_tokens_i32)
    var h = Int(hidden_size_i32)
    var inter = Int(inter_size_i32)
    var sh_inter = Int(shared_inter_size_i32)
    var n_exp = Int(n_experts_i32)
    var top_k = Int(top_k_i32)
    var routing_mode = Int(routing_mode_i32)
    var do_renorm = renorm_i32 != Int32(0)

    if (
        m_tokens <= 0
        or m_tokens > _INK_MAX_M
        or h <= 0
        or inter <= 0
        or n_exp <= 0
        or top_k <= 0
        or top_k > n_exp
        or routing_mode < 0
        or routing_mode > 1
    ):
        return Int32(-1)
    if (
        Int(x_in) == 0
        or gate_up_ptrs_addr == 0
        or down_ptrs_addr == 0
        or Int(out_f32) == 0
        or (router_logits_addr == 0 and router_w_addr == 0)
    ):
        return Int32(-2)
    if hrq_fmt_i32 != Int32(0):
        if _hrq_group_bytes(hrq_fmt_i32) < 0 or (h & 127) != 0 or (inter & 127) != 0:
            return Int32(-3)
        if gate_up_sc_addr == 0 or down_sc_addr == 0:
            return Int32(-2)

    var eff_t = Int(n_threads_i32) if Int(n_threads_i32) > 0 else default_num_threads()
    var pool_ptr = hrq_get_pool_ptr(eff_t) if eff_t > 1 else 0

    # 1. Obtain router logits [M, E].
    var logits_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * n_exp))
    var logits_buf = logits_alloc.unsafe_ptr()
    if router_logits_addr != 0:
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=router_logits_addr)
        var tot = m_tokens * n_exp
        var i = 0
        while i + 8 <= tot:
            logits_buf.unsafe_store[width=8](i, src.unsafe_load[width=8](i))
            i += 8
        while i < tot:
            logits_buf.unsafe_store(i, src.unsafe_load(i))
            i += 1
    else:
        _fp32_linear_m(Int(x_in), router_w_addr, Int(logits_buf), m_tokens, n_exp, h, pool_ptr, eff_t)

    # 2. SIMD top-K routing (softmax or sigmoid+bias+route_scale).
    var total_jobs = m_tokens * top_k
    var topk_ids_alloc = alloc(Layout[Int32, alignment=ALIGN_64](count=total_jobs))
    var topk_w_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=total_jobs))
    var sel_scores_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=n_exp))
    var sig_scores_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=n_exp))
    var used_alloc = alloc(Layout[UInt8, alignment=ALIGN_64](count=n_exp))

    var topk_ids = topk_ids_alloc.unsafe_ptr()
    var topk_w = topk_w_alloc.unsafe_ptr()
    var sel_scores = sel_scores_alloc.unsafe_ptr()
    var sig_scores = sig_scores_alloc.unsafe_ptr()
    var used = used_alloc.unsafe_ptr()

    var has_rbias = router_bias_addr != 0
    var rbias = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=router_bias_addr)

    for m in range(m_tokens):
        var l_row = logits_buf.unsafe_offset(m * n_exp)
        var id_row = topk_ids.unsafe_offset(m * top_k)
        var w_row = topk_w.unsafe_offset(m * top_k)

        for e in range(n_exp):
            used.unsafe_store(e, UInt8(0))

        if routing_mode == 0:
            for e in range(n_exp):
                sel_scores.unsafe_store(e, l_row.unsafe_load(e))
        else:
            var v_one = SIMD[DType.float32, 8](1.0)
            var e = 0
            while e + 8 <= n_exp:
                var lv = l_row.unsafe_load[width=8](e)
                var sv = v_one / (v_one + exp(-lv))
                sig_scores.unsafe_store[width=8](e, sv)
                if has_rbias:
                    sel_scores.unsafe_store[width=8](e, sv + rbias.unsafe_load[width=8](e))
                else:
                    sel_scores.unsafe_store[width=8](e, sv)
                e += 8
            while e < n_exp:
                var lv = l_row.unsafe_load(e)
                var sv = Float32(1.0) / (Float32(1.0) + exp(-lv))
                sig_scores.unsafe_store(e, sv)
                sel_scores.unsafe_store(e, sv + (rbias.unsafe_load(e) if has_rbias else Float32(0.0)))
                e += 1

        # Deterministic top-K selection with smallest-ID tie breaking.
        for k in range(top_k):
            var best_e = -1
            var best_v = Float32(-1e30)
            for e in range(n_exp):
                if used.unsafe_load(e) == UInt8(0):
                    var v = sel_scores.unsafe_load(e)
                    if best_e < 0 or v > best_v:
                        best_v = v
                        best_e = e
            used.unsafe_store(best_e, UInt8(1))
            id_row.unsafe_store(k, Int32(best_e))

        if routing_mode == 0:
            if do_renorm:
                var max_v = l_row.unsafe_load(Int(id_row.unsafe_load(0)))
                for k in range(1, top_k):
                    var v = l_row.unsafe_load(Int(id_row.unsafe_load(k)))
                    if v > max_v:
                        max_v = v
                var sum_e = Float32(0.0)
                for k in range(top_k):
                    var ev = exp(l_row.unsafe_load(Int(id_row.unsafe_load(k))) - max_v)
                    w_row.unsafe_store(k, ev)
                    sum_e += ev
                var inv_s = route_scale / (sum_e if sum_e > Float32(1e-12) else Float32(1e-12))
                for k in range(top_k):
                    w_row.unsafe_store(k, w_row.unsafe_load(k) * inv_s)
            else:
                var max_v = l_row.unsafe_load(0)
                for e in range(1, n_exp):
                    var v = l_row.unsafe_load(e)
                    if v > max_v:
                        max_v = v
                var sum_e = Float32(0.0)
                for e in range(n_exp):
                    sum_e += exp(l_row.unsafe_load(e) - max_v)
                var inv_s = route_scale / (sum_e if sum_e > Float32(1e-12) else Float32(1e-12))
                for k in range(top_k):
                    var eid = Int(id_row.unsafe_load(k))
                    w_row.unsafe_store(k, exp(l_row.unsafe_load(eid) - max_v) * inv_s)
        else:
            var sum_g = Float32(0.0)
            for k in range(top_k):
                var eid = Int(id_row.unsafe_load(k))
                var g = sig_scores.unsafe_load(eid)
                w_row.unsafe_store(k, g)
                sum_g += g
            var mult = (
                route_scale / (sum_g if sum_g > Float32(1e-12) else Float32(1e-12))
                if do_renorm
                else route_scale
            )
            for k in range(top_k):
                w_row.unsafe_store(k, w_row.unsafe_load(k) * mult)

    if topk_ids_out_addr != 0:
        var dst_ids = Pointer[Int32, MutAnyOrigin](unsafe_from_address=topk_ids_out_addr)
        for i in range(total_jobs):
            dst_ids.unsafe_store(i, topk_ids.unsafe_load(i))
    if topk_w_out_addr != 0:
        var dst_w = Pointer[Float32, MutAnyOrigin](unsafe_from_address=topk_w_out_addr)
        for i in range(total_jobs):
            dst_w.unsafe_store(i, topk_w.unsafe_load(i))

    # 3. Counting sort jobs by expert_id in ascending order for decode-once + deterministic PSR sum.
    var counts_alloc = alloc(Layout[Int32, alignment=ALIGN_64](count=n_exp))
    var offsets_alloc = alloc(Layout[Int32, alignment=ALIGN_64](count=n_exp + 1))
    var cursor_alloc = alloc(Layout[Int32, alignment=ALIGN_64](count=n_exp))
    var grp_toks_alloc = alloc(Layout[Int32, alignment=ALIGN_64](count=total_jobs))
    var grp_w_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=total_jobs))

    var counts = counts_alloc.unsafe_ptr()
    var offsets = offsets_alloc.unsafe_ptr()
    var cursors = cursor_alloc.unsafe_ptr()
    var grp_toks = grp_toks_alloc.unsafe_ptr()
    var grp_w = grp_w_alloc.unsafe_ptr()

    for e in range(n_exp):
        counts.unsafe_store(e, Int32(0))
    for m in range(m_tokens):
        for k in range(top_k):
            var eid = Int(topk_ids.unsafe_load(m * top_k + k))
            counts.unsafe_store(eid, counts.unsafe_load(eid) + Int32(1))

    var run_off = Int32(0)
    for e in range(n_exp):
        offsets.unsafe_store(e, run_off)
        cursors.unsafe_store(e, run_off)
        run_off += counts.unsafe_load(e)
    offsets.unsafe_store(n_exp, run_off)

    for m in range(m_tokens):
        for k in range(top_k):
            var idx = m * top_k + k
            var eid = Int(topk_ids.unsafe_load(idx))
            var dst_pos = Int(cursors.unsafe_load(eid))
            cursors.unsafe_store(eid, Int32(dst_pos + 1))
            grp_toks.unsafe_store(dst_pos, Int32(m))
            grp_w.unsafe_store(dst_pos, topk_w.unsafe_load(idx))

    # Zero output buffer [M, H].
    var out_tot = m_tokens * h
    var zi = 0
    while zi + 8 <= out_tot:
        out_f32.unsafe_store[width=8](zi, SIMD[DType.float32, 8](0.0))
        zi += 8
    while zi < out_tot:
        out_f32.unsafe_store(zi, Float32(0.0))
        zi += 1

    # 4. Stream each active expert ONCE across all m_e tokens routed to it (ascending eid order).
    var max_grp = m_tokens if m_tokens >= 1 else 1
    var x_grp_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=max_grp * h))
    var gu_grp_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=max_grp * 2 * inter))
    var mid_grp_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=max_grp * inter))
    var dn_grp_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=max_grp * h))

    var x_grp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x_grp_alloc.unsafe_ptr()))
    var gu_grp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(gu_grp_alloc.unsafe_ptr()))
    var mid_grp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(mid_grp_alloc.unsafe_ptr()))
    var dn_grp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(dn_grp_alloc.unsafe_ptr()))

    var gu_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=gate_up_ptrs_addr)
    var dn_ptrs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=down_ptrs_addr)
    var gu_scs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=gate_up_sc_addr)
    var dn_scs = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=down_sc_addr)

    for eid in range(n_exp):
        var lo = Int(offsets.unsafe_load(eid))
        var hi = Int(offsets.unsafe_load(eid + 1))
        var m_e = hi - lo
        if m_e <= 0:
            continue

        # Process expert in batches of at most m_tokens (always <= max_grp since top-K per token is distinct).
        var off_j = 0
        while off_j < m_e:
            var chunk = m_e - off_j
            if chunk > max_grp:
                chunk = max_grp

            for j in range(chunk):
                var tok = Int(grp_toks.unsafe_load(lo + off_j + j))
                var src = x_in.unsafe_offset(tok * h)
                var dst = x_grp.unsafe_offset(j * h)
                var d = 0
                while d + 8 <= h:
                    dst.unsafe_store[width=8](d, src.unsafe_load[width=8](d))
                    d += 8
                while d < h:
                    dst.unsafe_store(d, src.unsafe_load(d))
                    d += 1

            var gu_w_addr = Int(gu_ptrs.unsafe_load(eid))
            var gu_s_addr = Int(gu_scs.unsafe_load(eid)) if gate_up_sc_addr != 0 else 0
            var dn_w_addr = Int(dn_ptrs.unsafe_load(eid))
            var dn_s_addr = Int(dn_scs.unsafe_load(eid)) if down_sc_addr != 0 else 0

            var rc1 = _frontier_linear_m(
                hrq_fmt_i32,
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(x_grp)),
                gu_w_addr,
                gu_s_addr,
                signs_in_addr,
                gu_grp,
                chunk,
                2 * inter,
                h,
                pool_ptr,
                eff_t,
            )
            if rc1 != Int32(0):
                dealloc(dn_grp_alloc^)
                dealloc(mid_grp_alloc^)
                dealloc(gu_grp_alloc^)
                dealloc(x_grp_alloc^)
                dealloc(grp_w_alloc^)
                dealloc(grp_toks_alloc^)
                dealloc(cursor_alloc^)
                dealloc(offsets_alloc^)
                dealloc(counts_alloc^)
                dealloc(used_alloc^)
                dealloc(sig_scores_alloc^)
                dealloc(sel_scores_alloc^)
                dealloc(topk_w_alloc^)
                dealloc(topk_ids_alloc^)
                dealloc(logits_alloc^)
                return rc1

            for j in range(chunk):
                var g_row = gu_grp.unsafe_offset(j * 2 * inter)
                var u_row = gu_grp.unsafe_offset(j * 2 * inter + inter)
                _apply_act_mul_row(
                    g_row, u_row, mid_grp.unsafe_offset(j * inter), inter, act_kind_i32, gate_cap, up_cap
                )

            var rc2 = _frontier_linear_m(
                hrq_fmt_i32,
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(mid_grp)),
                dn_w_addr,
                dn_s_addr,
                down_signs_addr,
                dn_grp,
                chunk,
                h,
                inter,
                pool_ptr,
                eff_t,
            )
            if rc2 != Int32(0):
                dealloc(dn_grp_alloc^)
                dealloc(mid_grp_alloc^)
                dealloc(gu_grp_alloc^)
                dealloc(x_grp_alloc^)
                dealloc(grp_w_alloc^)
                dealloc(grp_toks_alloc^)
                dealloc(cursor_alloc^)
                dealloc(offsets_alloc^)
                dealloc(counts_alloc^)
                dealloc(used_alloc^)
                dealloc(sig_scores_alloc^)
                dealloc(sel_scores_alloc^)
                dealloc(topk_w_alloc^)
                dealloc(topk_ids_alloc^)
                dealloc(logits_alloc^)
                return rc2

            # Deterministic PSR accumulation in strictly ascending eid order.
            for j in range(chunk):
                var tok = Int(grp_toks.unsafe_load(lo + off_j + j))
                var wt = grp_w.unsafe_load(lo + off_j + j)
                var vw = SIMD[DType.float32, 8](wt)
                var dst = out_f32.unsafe_offset(tok * h)
                var src = dn_grp.unsafe_offset(j * h)
                var d = 0
                while d + 8 <= h:
                    dst.unsafe_store[width=8](d, dst.unsafe_load[width=8](d) + src.unsafe_load[width=8](d) * vw)
                    d += 8
                while d < h:
                    dst.unsafe_store(d, dst.unsafe_load(d) + src.unsafe_load(d) * wt)
                    d += 1

            off_j += chunk

    # 5. Optional Shared Expert (with optional sigmoid scalar gate).
    if shared_gu_ptr_addr != 0 and shared_down_ptr_addr != 0 and sh_inter > 0:
        var sh_gu_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * 2 * sh_inter))
        var sh_mid_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * sh_inter))
        var sh_dn_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * h))
        var sh_gu = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(sh_gu_alloc.unsafe_ptr()))
        var sh_mid = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(sh_mid_alloc.unsafe_ptr()))
        var sh_dn = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(sh_dn_alloc.unsafe_ptr()))

        _ = _frontier_linear_m(
            hrq_fmt_i32,
            x_in,
            shared_gu_ptr_addr,
            shared_gu_sc_addr,
            shared_signs_in_addr,
            sh_gu,
            m_tokens,
            2 * sh_inter,
            h,
            pool_ptr,
            eff_t,
        )
        for m in range(m_tokens):
            _apply_act_mul_row(
                sh_gu.unsafe_offset(m * 2 * sh_inter),
                sh_gu.unsafe_offset(m * 2 * sh_inter + sh_inter),
                sh_mid.unsafe_offset(m * sh_inter),
                sh_inter,
                act_kind_i32,
                gate_cap,
                up_cap,
            )
        _ = _frontier_linear_m(
            hrq_fmt_i32,
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(sh_mid)),
            shared_down_ptr_addr,
            shared_down_sc_addr,
            shared_down_signs_addr,
            sh_dn,
            m_tokens,
            h,
            sh_inter,
            pool_ptr,
            eff_t,
        )
        for m in range(m_tokens):
            var sg = Float32(1.0)
            if shared_gate_w_addr != 0:
                var gw = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=shared_gate_w_addr)
                var dot = _dot_f32_simd(x_in.unsafe_offset(m * h), gw, h)
                sg = Float32(1.0) / (Float32(1.0) + exp(-dot))
            var vsg = SIMD[DType.float32, 8](sg)
            var dst = out_f32.unsafe_offset(m * h)
            var src = sh_dn.unsafe_offset(m * h)
            var d = 0
            while d + 8 <= h:
                dst.unsafe_store[width=8](d, dst.unsafe_load[width=8](d) + src.unsafe_load[width=8](d) * vsg)
                d += 8
            while d < h:
                dst.unsafe_store(d, dst.unsafe_load(d) + src.unsafe_load(d) * sg)
                d += 1

        dealloc(sh_dn_alloc^)
        dealloc(sh_mid_alloc^)
        dealloc(sh_gu_alloc^)

    dealloc(dn_grp_alloc^)
    dealloc(mid_grp_alloc^)
    dealloc(gu_grp_alloc^)
    dealloc(x_grp_alloc^)
    dealloc(grp_w_alloc^)
    dealloc(grp_toks_alloc^)
    dealloc(cursor_alloc^)
    dealloc(offsets_alloc^)
    dealloc(counts_alloc^)
    dealloc(used_alloc^)
    dealloc(sig_scores_alloc^)
    dealloc(sel_scores_alloc^)
    dealloc(topk_w_alloc^)
    dealloc(topk_ids_alloc^)
    dealloc(logits_alloc^)
    return Int32(0)


# 6. Single-Call Whole-Model Frontier Layer Schedule Executor (M=1..8)

def _cpu_qsa_sparse_attn_m(
    q_in: Pointer[Float32, ImmutAnyOrigin],
    k_cache_addr: Int,
    k_scales_addr: Int,
    v_cache_addr: Int,
    v_scales_addr: Int,
    summary_k_addr: Int,
    out_f32: Pointer[Float32, MutAnyOrigin],
    m_tokens: Int,
    h_q: Int,
    h_kv: Int,
    head_dim: Int,
    pos_start: Int,
    max_seq: Int,
    page_size: Int,
    top_k_blocks: Int,
    n_sink_blocks: Int,
    n_local_blocks: Int,
    kv_mode: Int,
    attn_scale: Float32,
):
    """Causal block-sparse QSA attention (page_size=4, sink + local + top-K summary blocks)."""
    var gqa = h_q // h_kv
    var eff_ps = page_size if page_size >= 1 else 4
    var padded_dim = _next_pow2_min64(head_dim)
    var k_buf = stack_allocation[_INK_MAX_DIM, Float32]()
    var v_buf = stack_allocation[_INK_MAX_DIM, Float32]()
    var max_blocks = (max_seq + eff_ps - 1) // eff_ps
    var has_sum = summary_k_addr != 0
    var sum_k = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=summary_k_addr)

    var blk_scores_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=max_blocks if max_blocks > 0 else 1))
    var blk_sel_alloc = alloc(Layout[UInt8, alignment=ALIGN_64](count=max_blocks if max_blocks > 0 else 1))
    var blk_scores = blk_scores_alloc.unsafe_ptr()
    var blk_sel = blk_sel_alloc.unsafe_ptr()
    var acc_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=head_dim))
    var acc = acc_alloc.unsafe_ptr()

    for mt in range(m_tokens):
        var q_pos = pos_start + mt
        var seq_len_t = q_pos + 1
        var n_blks = (seq_len_t + eff_ps - 1) // eff_ps

        for qh in range(h_q):
            var kvh = qh // gqa
            var kv_base = kvh * max_seq
            var q_row = q_in.unsafe_offset((mt * h_q + qh) * head_dim)

            var use_sparse = top_k_blocks > 0 and n_blks > top_k_blocks
            if use_sparse:
                for b in range(n_blks):
                    blk_sel.unsafe_store(b, UInt8(0))
                var chosen = 0
                var sink_end = n_sink_blocks if n_sink_blocks < n_blks else n_blks
                for b in range(sink_end):
                    blk_sel.unsafe_store(b, UInt8(1))
                    chosen += 1
                var loc_start = n_blks - n_local_blocks
                if loc_start < 0:
                    loc_start = 0
                for b in range(loc_start, n_blks):
                    if blk_sel.unsafe_load(b) == UInt8(0):
                        blk_sel.unsafe_store(b, UInt8(1))
                        chosen += 1

                if chosen < top_k_blocks:
                    for b in range(n_blks):
                        if blk_sel.unsafe_load(b) == UInt8(0):
                            if has_sum:
                                var sk = sum_k.unsafe_offset((kvh * max_blocks + b) * head_dim)
                                blk_scores.unsafe_store(b, _dot_f32_simd(q_row, sk, head_dim))
                            else:
                                # Fallback summary: score against block's first token key.
                                var t0 = b * eff_ps
                                _kv_load_slot_f32(
                                    k_cache_addr, k_scales_addr, kv_base + (t0 % max_seq),
                                    head_dim, padded_dim, kv_mode, k_buf,
                                )
                                blk_scores.unsafe_store(b, _dot_f32_simd(q_row, k_buf, head_dim))

                    while chosen < top_k_blocks:
                        var best_b = -1
                        var best_s = Float32(-1e30)
                        for b in range(n_blks):
                            if blk_sel.unsafe_load(b) == UInt8(0):
                                var s = blk_scores.unsafe_load(b)
                                if best_b < 0 or s > best_s:
                                    best_s = s
                                    best_b = b
                        if best_b < 0:
                            break
                        blk_sel.unsafe_store(best_b, UInt8(1))
                        chosen += 1

            var d = 0
            while d + 8 <= head_dim:
                acc.unsafe_store[width=8](d, SIMD[DType.float32, 8](0.0))
                d += 8
            while d < head_dim:
                acc.unsafe_store(d, Float32(0.0))
                d += 1
            var m_max = Float32(-1e30)
            var l_sum = Float32(0.0)
            var seen = False

            for b in range(n_blks):
                if use_sparse and blk_sel.unsafe_load(b) == UInt8(0):
                    continue
                var t_start = b * eff_ps
                var t_end = t_start + eff_ps
                if t_end > seq_len_t:
                    t_end = seq_len_t
                for t in range(t_start, t_end):
                    var kv_slot = kv_base + (t if t < max_seq else (t % max_seq))
                    _kv_load_slot_f32(
                        k_cache_addr, k_scales_addr, kv_slot, head_dim, padded_dim, kv_mode, k_buf
                    )
                    _kv_load_slot_f32(
                        v_cache_addr, v_scales_addr, kv_slot, head_dim, padded_dim, kv_mode, v_buf
                    )
                    var score = _dot_f32_simd(q_row, k_buf, head_dim) * attn_scale
                    if (not seen) or score > m_max:
                        var alpha = Float32(0.0) if (not seen) else exp(m_max - score)
                        m_max = score
                        l_sum = l_sum * alpha + Float32(1.0)
                        seen = True
                        var va = SIMD[DType.float32, 8](alpha)
                        d = 0
                        while d + 8 <= head_dim:
                            acc.unsafe_store[width=8](
                                d, acc.unsafe_load[width=8](d) * va + v_buf.unsafe_load[width=8](d)
                            )
                            d += 8
                        while d < head_dim:
                            acc.unsafe_store(d, acc.unsafe_load(d) * alpha + v_buf.unsafe_load(d))
                            d += 1
                    else:
                        var w = exp(score - m_max)
                        l_sum += w
                        var vw = SIMD[DType.float32, 8](w)
                        d = 0
                        while d + 8 <= head_dim:
                            acc.unsafe_store[width=8](
                                d, acc.unsafe_load[width=8](d) + v_buf.unsafe_load[width=8](d) * vw
                            )
                            d += 8
                        while d < head_dim:
                            acc.unsafe_store(d, acc.unsafe_load(d) + v_buf.unsafe_load(d) * w)
                            d += 1

            var inv_l = Float32(1.0) / (l_sum if l_sum > Float32(1e-12) else Float32(1e-12))
            var vi = SIMD[DType.float32, 8](inv_l)
            var y_row = out_f32.unsafe_offset((mt * h_q + qh) * head_dim)
            d = 0
            while d + 8 <= head_dim:
                y_row.unsafe_store[width=8](d, acc.unsafe_load[width=8](d) * vi)
                d += 8
            while d < head_dim:
                y_row.unsafe_store(d, acc.unsafe_load(d) * inv_l)
                d += 1

    dealloc(acc_alloc^)
    dealloc(blk_sel_alloc^)
    dealloc(blk_scores_alloc^)


def cpu_forward_frontier_layers_m_impl(
    x_in_out: Pointer[Float32, MutAnyOrigin],
    token_ids_addr: Int,
    layer_descs: Pointer[Int64, ImmutAnyOrigin],
    layer_f32_params: Pointer[Float32, ImmutAnyOrigin],
    global_cfg: Pointer[Int64, ImmutAnyOrigin],
    global_f32: Pointer[Float32, ImmutAnyOrigin],
    logits_out_addr: Int,
) -> Int32:
    """Single-C-ABI-call whole-model frontier forward loop (Attn|Inkling|GDN|QSA + Dense|MoE + LoopCtrl + Engram)."""
    if Int(x_in_out) == 0 or Int(layer_descs) == 0 or Int(layer_f32_params) == 0 or Int(global_cfg) == 0 or Int(global_f32) == 0:
        return Int32(-2)

    var m_tokens = Int(global_cfg.unsafe_load(0))
    var n_steps = Int(global_cfg.unsafe_load(1))
    var h = Int(global_cfg.unsafe_load(2))
    var pos_start = Int(global_cfg.unsafe_load(3))
    var max_seq = Int(global_cfg.unsafe_load(4))
    var n_threads = Int(global_cfg.unsafe_load(5))
    var final_norm_w_addr = Int(global_cfg.unsafe_load(6))
    var lm_fmt = Int32(global_cfg.unsafe_load(7))
    var lm_vocab = Int(global_cfg.unsafe_load(8))
    var lm_packed_addr = Int(global_cfg.unsafe_load(9))
    var lm_scales_addr = Int(global_cfg.unsafe_load(10))
    var lm_signs_addr = Int(global_cfg.unsafe_load(11))
    var last_only = Int(global_cfg.unsafe_load(12)) != 0

    var engram_fmt = Int32(global_cfg.unsafe_load(13))
    var engram_table_addr = Int(global_cfg.unsafe_load(14))
    var engram_fd = Int32(global_cfg.unsafe_load(15))
    var engram_data_offset = global_cfg.unsafe_load(16)
    var engram_num_rows = global_cfg.unsafe_load(17)
    var engram_row_dim = Int(global_cfg.unsafe_load(18))
    var engram_row_stride = global_cfg.unsafe_load(19)
    var engram_tile_len = Int32(global_cfg.unsafe_load(20))
    var engram_trellis_depth = Int32(global_cfg.unsafe_load(21))
    var engram_a0_a1 = Int(global_cfg.unsafe_load(22))
    var engram_lut_addr = Int(global_cfg.unsafe_load(23))

    var rms_eps = global_f32.unsafe_load(0)
    var softcap = global_f32.unsafe_load(1)
    var engram_scale = global_f32.unsafe_load(2)
    if engram_scale == Float32(0.0):
        engram_scale = Float32(1.0)

    if m_tokens <= 0 or m_tokens > _INK_MAX_M or h <= 0 or n_steps < 0 or max_seq <= 0:
        return Int32(-1)

    var eff_t = n_threads if n_threads > 0 else default_num_threads()
    var pool_ptr = hrq_get_pool_ptr(eff_t) if eff_t > 1 else 0

    # Optional pre-Layer-0 NGQ2/Q8/Q4/Q5K/BF16 Engram/PLE gather.
    var has_engram = engram_fmt > Int32(0) and token_ids_addr != 0 and engram_row_dim == h
    var engram_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=(m_tokens * h) if has_engram else 1))
    var engram_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(engram_alloc.unsafe_ptr()))
    if has_engram:
        var a0 = Int32(engram_a0_a1 & 0xFFFF)
        var a1 = Int32((engram_a0_a1 >> 16) & 0xFFFF)
        var erc = engram_gather_decode_f32(
            engram_fmt,
            engram_table_addr,
            engram_fd,
            engram_data_offset,
            Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=token_ids_addr),
            Int32(m_tokens),
            engram_num_rows,
            Int32(engram_row_dim),
            engram_row_stride,
            engram_tile_len,
            engram_trellis_depth,
            a0,
            a1,
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=engram_lut_addr),
            engram_buf,
        )
        if erc != Int32(0):
            dealloc(engram_alloc^)
            return erc

        # Check if any layer uses gated per-layer Engram; otherwise fold pre-Layer-0 immediately.
        var any_layer_engram = False
        for s in range(n_steps):
            if layer_descs.unsafe_load(s * FRONTIER_DESC_STRIDE + 61) != Int64(0):
                any_layer_engram = True
                break
        if not any_layer_engram:
            var v_es = SIMD[DType.float32, 8](engram_scale)
            var tot = m_tokens * h
            var i = 0
            while i + 8 <= tot:
                x_in_out.unsafe_store[width=8](
                    i, x_in_out.unsafe_load[width=8](i) + engram_buf.unsafe_load[width=8](i) * v_es
                )
                i += 8
            while i < tot:
                x_in_out.unsafe_store(i, x_in_out.unsafe_load(i) + engram_buf.unsafe_load(i) * engram_scale)
                i += 1

    # Allocate reusable scratch buffers sized to the largest step in the schedule.
    var max_qkv = h * 4
    var max_attn = h * 2
    var max_inter = h * 4
    for s in range(n_steps):
        var d_off = s * FRONTIER_DESC_STRIDE
        var h_q = Int(layer_descs.unsafe_load(d_off + 6))
        var h_kv = Int(layer_descs.unsafe_load(d_off + 7))
        var hd = Int(layer_descs.unsafe_load(d_off + 8))
        var aux = Int(layer_descs.unsafe_load(d_off + 9))
        var inter = Int(layer_descs.unsafe_load(d_off + 40))
        var q_d = h_q * hd
        var m_k = Int32(layer_descs.unsafe_load(d_off + 0))
        var kv_d = h_kv * (aux if m_k == FRONTIER_MIXER_GDN else hd)
        var qkv_d = (2 * q_d + kv_d) if m_k == FRONTIER_MIXER_GDN else (q_d + 2 * kv_d)
        if qkv_d > max_qkv:
            max_qkv = qkv_d
        if q_d > max_attn:
            max_attn = q_d
        if kv_d > max_attn:
            max_attn = kv_d
        if h_q * aux > max_attn:
            max_attn = h_q * aux
        if 2 * h_kv > max_attn:
            max_attn = 2 * h_kv
        if inter > max_inter:
            max_inter = inter

    var x_norm_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * h))
    var res_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * h))
    var qkv_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * max_qkv))
    var aux_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * max_attn))
    var aux2_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * max_attn))
    var attn_out_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * max_attn))
    var gu_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * 2 * max_inter))
    var mid_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * max_inter))
    var tmp1_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * max_attn))
    var tmp2_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=m_tokens * max_attn))

    var x_norm = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x_norm_alloc.unsafe_ptr()))
    var res_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(res_alloc.unsafe_ptr()))
    var qkv_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(qkv_alloc.unsafe_ptr()))
    var aux_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(aux_alloc.unsafe_ptr()))
    var aux2_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(aux2_alloc.unsafe_ptr()))
    var attn_out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(attn_out_alloc.unsafe_ptr()))
    var gu_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(gu_alloc.unsafe_ptr()))
    var mid_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(mid_alloc.unsafe_ptr()))
    var tmp1_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(tmp1_alloc.unsafe_ptr()))
    var tmp2_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(tmp2_alloc.unsafe_ptr()))

    var status = Int32(0)

    for s in range(n_steps):
        var d_off = s * FRONTIER_DESC_STRIDE
        var f_off = s * FRONTIER_F32_STRIDE

        var mixer_kind = Int32(layer_descs.unsafe_load(d_off + 0))
        var ffn_kind = Int32(layer_descs.unsafe_load(d_off + 1))
        var res_kind = Int32(layer_descs.unsafe_load(d_off + 2))
        var lin_fmt = Int32(layer_descs.unsafe_load(d_off + 3))
        var in_norm_w = Int(layer_descs.unsafe_load(d_off + 4))
        var post_norm_w = Int(layer_descs.unsafe_load(d_off + 5))
        var h_q = Int(layer_descs.unsafe_load(d_off + 6))
        var h_kv = Int(layer_descs.unsafe_load(d_off + 7))
        var hd = Int(layer_descs.unsafe_load(d_off + 8))
        var aux_dim = Int(layer_descs.unsafe_load(d_off + 9))
        var sw_or_k = Int(layer_descs.unsafe_load(d_off + 10))
        var kv_mode = Int(layer_descs.unsafe_load(d_off + 11))

        var qkv_w = Int(layer_descs.unsafe_load(d_off + 12))
        var qkv_sc = Int(layer_descs.unsafe_load(d_off + 13))
        var qkv_sg = Int(layer_descs.unsafe_load(d_off + 14))
        var k_w = Int(layer_descs.unsafe_load(d_off + 15))
        var k_sc = Int(layer_descs.unsafe_load(d_off + 16))
        var k_sg = Int(layer_descs.unsafe_load(d_off + 17))
        var v_w = Int(layer_descs.unsafe_load(d_off + 18))
        var v_sc = Int(layer_descs.unsafe_load(d_off + 19))
        var v_sg = Int(layer_descs.unsafe_load(d_off + 20))
        var o_w = Int(layer_descs.unsafe_load(d_off + 21))
        var o_sc = Int(layer_descs.unsafe_load(d_off + 22))
        var o_sg = Int(layer_descs.unsafe_load(d_off + 23))

        var k_cache = Int(layer_descs.unsafe_load(d_off + 24))
        var k_cache_sc = Int(layer_descs.unsafe_load(d_off + 25))
        var v_cache = Int(layer_descs.unsafe_load(d_off + 26))
        var v_cache_sc = Int(layer_descs.unsafe_load(d_off + 27))
        var q_norm_w = Int(layer_descs.unsafe_load(d_off + 28))
        var k_norm_w = Int(layer_descs.unsafe_load(d_off + 29))
        var cos_or_rel = Int(layer_descs.unsafe_load(d_off + 30))
        var sin_or_sink = Int(layer_descs.unsafe_load(d_off + 31))
        var q_rel_w = Int(layer_descs.unsafe_load(d_off + 32))
        var gate_w = Int(layer_descs.unsafe_load(d_off + 33))
        var conv_ring = Int(layer_descs.unsafe_load(d_off + 34))
        var conv_taps = Int(layer_descs.unsafe_load(d_off + 35))
        var conv_pos = Int(layer_descs.unsafe_load(d_off + 36))
        var rel_ext_or_ps = Int(layer_descs.unsafe_load(d_off + 37))
        var rel_h_or_sinkb = Int(layer_descs.unsafe_load(d_off + 38))
        var nfloor_or_locb = Int(layer_descs.unsafe_load(d_off + 39))

        var ffn_inter = Int(layer_descs.unsafe_load(d_off + 40))
        var ffn_sh_inter = Int(layer_descs.unsafe_load(d_off + 41))
        var ffn_n_exp = Int(layer_descs.unsafe_load(d_off + 42))
        var ffn_top_k = Int(layer_descs.unsafe_load(d_off + 43))
        var ffn_rmode = Int32(layer_descs.unsafe_load(d_off + 44))
        var ffn_renorm = Int32(layer_descs.unsafe_load(d_off + 45))
        var ffn_act = Int32(layer_descs.unsafe_load(d_off + 46))
        var ffn_rw = Int(layer_descs.unsafe_load(d_off + 47))
        var ffn_rb = Int(layer_descs.unsafe_load(d_off + 48))
        var ffn_gu_w = Int(layer_descs.unsafe_load(d_off + 49))
        var ffn_gu_sc = Int(layer_descs.unsafe_load(d_off + 50))
        var ffn_gu_sg = Int(layer_descs.unsafe_load(d_off + 51))
        var ffn_dn_w = Int(layer_descs.unsafe_load(d_off + 52))
        var ffn_dn_sc = Int(layer_descs.unsafe_load(d_off + 53))
        var ffn_dn_sg = Int(layer_descs.unsafe_load(d_off + 54))
        var ffn_sgu_w = Int(layer_descs.unsafe_load(d_off + 55))
        var ffn_sgu_sc = Int(layer_descs.unsafe_load(d_off + 56))
        var ffn_sdn_w = Int(layer_descs.unsafe_load(d_off + 57))
        var ffn_sdn_sc = Int(layer_descs.unsafe_load(d_off + 58))
        var ffn_sgate_w = Int(layer_descs.unsafe_load(d_off + 59))
        var loop_ctrl_addr = Int(layer_descs.unsafe_load(d_off + 60))
        var engram_gate_addr = Int(layer_descs.unsafe_load(d_off + 61))
        var flags = Int(layer_descs.unsafe_load(d_off + 62))
        var update_cache = (flags & 1) == 0

        var attn_scale = layer_f32_params.unsafe_load(f_off + 0)
        var rel_scale = layer_f32_params.unsafe_load(f_off + 1)
        var qk_clip = layer_f32_params.unsafe_load(f_off + 2)
        var rel_clip = layer_f32_params.unsafe_load(f_off + 3)
        var v_norm_eps = layer_f32_params.unsafe_load(f_off + 4)
        var log_alpha = layer_f32_params.unsafe_load(f_off + 5)
        var route_scale = layer_f32_params.unsafe_load(f_off + 6)
        var g_cap = layer_f32_params.unsafe_load(f_off + 7)
        var u_cap = layer_f32_params.unsafe_load(f_off + 8)
        var step_eps = layer_f32_params.unsafe_load(f_off + 9)
        if step_eps <= Float32(0.0):
            step_eps = rms_eps

        # Optional per-layer gated Engram/PLE residual injection.
        if has_engram and engram_gate_addr != 0:
            var eg_w = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=engram_gate_addr)
            for m in range(m_tokens):
                var xm = x_in_out.unsafe_offset(m * h)
                var em = engram_buf.unsafe_offset(m * h)
                var g_val = Float32(1.0) / (Float32(1.0) + exp(-_dot_f32_simd(xm, eg_w, h))) * engram_scale
                var vg = SIMD[DType.float32, 8](g_val)
                var d = 0
                while d + 8 <= h:
                    xm.unsafe_store[width=8](d, xm.unsafe_load[width=8](d) + em.unsafe_load[width=8](d) * vg)
                    d += 8
                while d < h:
                    xm.unsafe_store(d, xm.unsafe_load(d) + em.unsafe_load(d) * g_val)
                    d += 1

        # Optional Inkling BlockRes / Rank-64 LoopCtrl pre-step transform.
        if res_kind == FRONTIER_RES_INKLING_LOOP and loop_ctrl_addr != 0:
            var lc = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=loop_ctrl_addr)
            var lc_rc = cpu_inkling_loop_ctrl_impl(
                Int(x_in_out),
                Int(lc.unsafe_load(0)),
                Int(lc.unsafe_load(1)),
                Int(lc.unsafe_load(2)),
                Int(lc.unsafe_load(3)),
                Int(lc.unsafe_load(4)),
                Int(lc.unsafe_load(5)),
                Int(lc.unsafe_load(6)),
                Int(lc.unsafe_load(7)),
                Int(lc.unsafe_load(8)),
                Int(lc.unsafe_load(9)),
                Int(lc.unsafe_load(10)),
                Int(lc.unsafe_load(11)),
                0,
                Int(x_in_out),
                Int(lc.unsafe_load(12)),
                0,
                Int32(m_tokens),
                Int32(lc.unsafe_load(13)),
                Int32(lc.unsafe_load(14)),
                Int32(lc.unsafe_load(15)),
                Int32(h),
                Int32(lc.unsafe_load(16)),
                Float32(0.0),
                step_eps,
            )
            if lc_rc != Int32(0):
                status = lc_rc
                break

        # 1. Input RMSNorm -> x_norm.
        if in_norm_w != 0:
            cpu_rmsnorm_f32_fast(
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(x_in_out)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=in_norm_w),
                x_norm,
                m_tokens,
                h,
                step_eps,
                Float32(0.0),
            )
        else:
            var tot = m_tokens * h
            for i in range(tot):
                x_norm.unsafe_store(i, x_in_out.unsafe_load(i))

        var x_norm_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(x_norm))
        var padded_hd = _next_pow2_min64(hd)

        # 2. Mixer step -> attn_out -> o_proj -> res_buf.
        if mixer_kind == FRONTIER_MIXER_GDN:
            var dk = hd
            var dv = aux_dim if aux_dim > 0 else hd
            var key_dim = h_q * dk
            var val_dim = h_kv * dv
            var qkv_dim = 2 * key_dim + val_dim

            # QKV projection -> qkv_buf, Z projection -> aux_buf, AB projection -> aux2_buf.
            status = _frontier_linear_m(
                lin_fmt, x_norm_immut, qkv_w, qkv_sc, qkv_sg, qkv_buf, m_tokens, qkv_dim, h, pool_ptr, eff_t
            )
            if status != Int32(0):
                break
            status = _frontier_linear_m(
                lin_fmt, x_norm_immut, k_w, k_sc, k_sg, aux_buf, m_tokens, val_dim, h, pool_ptr, eff_t
            )
            if status != Int32(0):
                break
            status = _frontier_linear_m(
                Int32(0), x_norm_immut, v_w, 0, 0, aux2_buf, m_tokens, 2 * h_kv, h, pool_ptr, eff_t
            )
            if status != Int32(0):
                break

            # Split aux2_buf [M, 2 * H_kv] into contiguous a_buf (tmp1_buf) and b_buf (tmp2_buf).
            for mt in range(m_tokens):
                for hv in range(h_kv):
                    tmp1_buf.unsafe_store(mt * h_kv + hv, aux2_buf.unsafe_load(mt * 2 * h_kv + hv))
                    tmp2_buf.unsafe_store(mt * h_kv + hv, aux2_buf.unsafe_load(mt * 2 * h_kv + h_kv + hv))

            status = cpu_gdn_step_m_impl(
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(qkv_buf)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(aux_buf)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(tmp1_buf)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(tmp2_buf)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=q_norm_w),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=k_norm_w),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=cos_or_rel),
                k_cache,
                k_cache_sc,
                v_cache,
                v_cache_sc,
                attn_out,
                Int32(m_tokens),
                Int32(h_q),
                Int32(h_kv),
                Int32(dk),
                Int32(dv),
                Int32(sw_or_k),
                Int32(rel_ext_or_ps),
                Int32(kv_mode),
                Int32(1) if update_cache else Int32(0),
                step_eps,
                Int32(eff_t),
            )
            if status != Int32(0):
                break

            status = _frontier_linear_m(
                lin_fmt,
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(attn_out)),
                o_w,
                o_sc,
                o_sg,
                res_buf,
                m_tokens,
                h,
                val_dim,
                pool_ptr,
                eff_t,
            )
            if status != Int32(0):
                break
        else:
            var q_dim = h_q * hd
            var kv_dim = h_kv * hd
            var qkv_dim = q_dim + 2 * kv_dim

            # Support fused QKV (k_w == 0) or split Q/K/V (Inkling passes 2-3).
            if k_w == 0 or v_w == 0:
                status = _frontier_linear_m(
                    lin_fmt, x_norm_immut, qkv_w, qkv_sc, qkv_sg, qkv_buf, m_tokens, qkv_dim, h, pool_ptr, eff_t
                )
                if status != Int32(0):
                    break
                # Separate Q [M, q_dim], K [M, kv_dim], V [M, kv_dim] into contiguous slices.
                for mt in range(m_tokens):
                    var src_q = qkv_buf.unsafe_offset(mt * qkv_dim)
                    var dst_q = aux_buf.unsafe_offset(mt * q_dim)
                    for i in range(q_dim):
                        dst_q.unsafe_store(i, src_q.unsafe_load(i))
            else:
                status = _frontier_linear_m(
                    lin_fmt, x_norm_immut, qkv_w, qkv_sc, qkv_sg, aux_buf, m_tokens, q_dim, h, pool_ptr, eff_t
                )
                if status != Int32(0):
                    break
                status = _frontier_linear_m(
                    lin_fmt, x_norm_immut, k_w, k_sc, k_sg, tmp1_buf, m_tokens, kv_dim, h, pool_ptr, eff_t
                )
                if status == Int32(0):
                    status = _frontier_linear_m(
                        lin_fmt, x_norm_immut, v_w, v_sc, v_sg, tmp2_buf, m_tokens, kv_dim, h, pool_ptr, eff_t
                    )
                if status == Int32(0):
                    for mt in range(m_tokens):
                        var k_src = tmp1_buf.unsafe_offset(mt * kv_dim)
                        var v_src = tmp2_buf.unsafe_offset(mt * kv_dim)
                        var k_dst = qkv_buf.unsafe_offset(mt * qkv_dim + q_dim)
                        var v_dst = qkv_buf.unsafe_offset(mt * qkv_dim + q_dim + kv_dim)
                        for i in range(kv_dim):
                            k_dst.unsafe_store(i, k_src.unsafe_load(i))
                            v_dst.unsafe_store(i, v_src.unsafe_load(i))
                if status != Int32(0):
                    break

            # Optional Q/K RMSNorm + RoPE (for standard Attn and QSA-Sparse, skipped for no-RoPE Inkling).
            var has_qn = q_norm_w != 0
            var has_kn = k_norm_w != 0
            var apply_rope = (mixer_kind == FRONTIER_MIXER_ATTN or mixer_kind == FRONTIER_MIXER_QSA) and (
                cos_or_rel != 0 and sin_or_sink != 0
            )
            var half_hd = hd >> 1

            for mt in range(m_tokens):
                var tok_pos = pos_start + mt
                var slot_pos = tok_pos if tok_pos < max_seq else (tok_pos % max_seq)
                var q_tok = aux_buf.unsafe_offset(mt * q_dim)
                for qh in range(h_q):
                    var qh_p = q_tok.unsafe_offset(qh * hd)
                    if has_qn:
                        _hrq_head_rmsnorm_inplace(
                            qh_p, Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=q_norm_w), hd, step_eps
                        )
                    if apply_rope:
                        _hrq_half_rope_inplace(
                            qh_p,
                            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=cos_or_rel).unsafe_offset(
                                slot_pos * half_hd
                            ),
                            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sin_or_sink).unsafe_offset(
                                slot_pos * half_hd
                            ),
                            hd,
                        )

                var k_tok = qkv_buf.unsafe_offset(mt * qkv_dim + q_dim)
                var v_tok = qkv_buf.unsafe_offset(mt * qkv_dim + q_dim + kv_dim)
                for kvh in range(h_kv):
                    var kh_p = k_tok.unsafe_offset(kvh * hd)
                    if has_kn:
                        _hrq_head_rmsnorm_inplace(
                            kh_p, Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=k_norm_w), hd, step_eps
                        )
                    if apply_rope:
                        _hrq_half_rope_inplace(
                            kh_p,
                            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=cos_or_rel).unsafe_offset(
                                slot_pos * half_hd
                            ),
                            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sin_or_sink).unsafe_offset(
                                slot_pos * half_hd
                            ),
                            hd,
                        )

            # Optional 4-tap dynamic causal conv on K before KV store (Inkling mode).
            if mixer_kind == FRONTIER_MIXER_INKLING and conv_ring != 0 and conv_taps != 0 and conv_pos != 0:
                for mt in range(m_tokens):
                    var src_k = qkv_buf.unsafe_offset(mt * qkv_dim + q_dim)
                    var dst_k = tmp1_buf.unsafe_offset(mt * kv_dim)
                    for i in range(kv_dim):
                        dst_k.unsafe_store(i, src_k.unsafe_load(i))
                status = cpu_inkling_dyn_conv4_impl(
                    Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(tmp1_buf)),
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=conv_ring),
                    Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=conv_taps),
                    Pointer[Int64, MutAnyOrigin](unsafe_from_address=conv_pos),
                    0,
                    0,
                    tmp2_buf,
                    Int32(m_tokens),
                    Int32(h_kv),
                    Int32(hd),
                    Int32(1),
                    Int32(1) if update_cache else Int32(0),
                    Int32(1) if update_cache else Int32(0),
                )
                if status == Int32(0):
                    for mt in range(m_tokens):
                        var src_k = tmp2_buf.unsafe_offset(mt * kv_dim)
                        var dst_k = qkv_buf.unsafe_offset(mt * qkv_dim + q_dim)
                        for i in range(kv_dim):
                            dst_k.unsafe_store(i, src_k.unsafe_load(i))
                if status != Int32(0):
                    break

            # Write K and V into KV cache slots.
            for mt in range(m_tokens):
                var tok_pos = pos_start + mt
                var slot_pos = tok_pos if tok_pos < max_seq else (tok_pos % max_seq)
                var k_tok = qkv_buf.unsafe_offset(mt * qkv_dim + q_dim)
                var v_tok = qkv_buf.unsafe_offset(mt * qkv_dim + q_dim + kv_dim)
                for kvh in range(h_kv):
                    var kv_slot = kvh * max_seq + slot_pos
                    _kv_store_slot_f32(
                        k_tok.unsafe_offset(kvh * hd), k_cache, k_cache_sc, kv_slot, hd, padded_hd, kv_mode
                    )
                    _kv_store_slot_f32(
                        v_tok.unsafe_offset(kvh * hd), v_cache, v_cache_sc, kv_slot, hd, padded_hd, kv_mode
                    )

            # Dispatch attention kernel.
            var eff_as = attn_scale if attn_scale > Float32(0.0) else (Float32(1.0) / sqrt(Float32(hd)))
            if mixer_kind == FRONTIER_MIXER_INKLING:
                var q_rel_addr_eff = 0
                var gate_addr_eff = 0
                if q_rel_w != 0 and aux_dim > 0:
                    _fp32_linear_m(
                        Int(x_norm), q_rel_w, Int(tmp1_buf), m_tokens, h_q * aux_dim, h, pool_ptr, eff_t
                    )
                    q_rel_addr_eff = Int(tmp1_buf)
                if gate_w != 0:
                    _fp32_linear_m(Int(x_norm), gate_w, Int(aux2_buf), m_tokens, q_dim, h, pool_ptr, eff_t)
                    gate_addr_eff = Int(aux2_buf)

                status = cpu_inkling_attn_m_impl(
                    Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(aux_buf)),
                    k_cache,
                    k_cache_sc,
                    v_cache,
                    v_cache_sc,
                    q_rel_addr_eff,
                    cos_or_rel,
                    sin_or_sink,
                    gate_addr_eff,
                    attn_out,
                    Int32(m_tokens),
                    Int32(h_q),
                    Int32(h_kv),
                    Int32(hd),
                    Int32(aux_dim),
                    Int32(pos_start),
                    Int32(max_seq),
                    Int32(sw_or_k),
                    Int32(rel_ext_or_ps),
                    Int32(rel_h_or_sinkb),
                    Int32(kv_mode),
                    eff_as,
                    rel_scale,
                    qk_clip,
                    rel_clip,
                    v_norm_eps,
                    Int32(nfloor_or_locb),
                    log_alpha,
                    Int32(eff_t),
                )
                if status != Int32(0):
                    break
            elif mixer_kind == FRONTIER_MIXER_QSA:
                _cpu_qsa_sparse_attn_m(
                    Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(aux_buf)),
                    k_cache,
                    k_cache_sc,
                    v_cache,
                    v_cache_sc,
                    q_rel_w,
                    attn_out,
                    m_tokens,
                    h_q,
                    h_kv,
                    hd,
                    pos_start,
                    max_seq,
                    rel_ext_or_ps,
                    sw_or_k,
                    rel_h_or_sinkb,
                    nfloor_or_locb,
                    kv_mode,
                    eff_as,
                )
            else:
                # Standard GQA causal attention via Inkling kernel with Inkling-specific features disabled.
                status = cpu_inkling_attn_m_impl(
                    Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(aux_buf)),
                    k_cache,
                    k_cache_sc,
                    v_cache,
                    v_cache_sc,
                    0,
                    0,
                    0,
                    0,
                    attn_out,
                    Int32(m_tokens),
                    Int32(h_q),
                    Int32(h_kv),
                    Int32(hd),
                    Int32(0),
                    Int32(pos_start),
                    Int32(max_seq),
                    Int32(sw_or_k),
                    Int32(0),
                    Int32(0),
                    Int32(kv_mode),
                    eff_as,
                    Float32(-1.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Int32(0),
                    Float32(0.0),
                    Int32(eff_t),
                )
                if status != Int32(0):
                    break

            status = _frontier_linear_m(
                lin_fmt,
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(attn_out)),
                o_w,
                o_sc,
                o_sg,
                res_buf,
                m_tokens,
                h,
                q_dim,
                pool_ptr,
                eff_t,
            )
            if status != Int32(0):
                break

        # 3. Residual add: x_in_out += res_buf.
        var tot = m_tokens * h
        var ri = 0
        while ri + 8 <= tot:
            x_in_out.unsafe_store[width=8](
                ri, x_in_out.unsafe_load[width=8](ri) + res_buf.unsafe_load[width=8](ri)
            )
            ri += 8
        while ri < tot:
            x_in_out.unsafe_store(ri, x_in_out.unsafe_load(ri) + res_buf.unsafe_load(ri))
            ri += 1

        # 4. Post-attention RMSNorm -> x_norm.
        if post_norm_w != 0:
            cpu_rmsnorm_f32_fast(
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(x_in_out)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=post_norm_w),
                x_norm,
                m_tokens,
                h,
                step_eps,
                Float32(0.0),
            )
        else:
            for i in range(tot):
                x_norm.unsafe_store(i, x_in_out.unsafe_load(i))

        # 5. FFN step (Dense MLP or Grouped MoE) -> res_buf.
        if ffn_kind == FRONTIER_FFN_MOE:
            status = cpu_moe_route_and_ffn_m_impl(
                x_norm_immut,
                0,
                ffn_rw,
                ffn_rb,
                ffn_gu_w,
                ffn_gu_sc,
                ffn_dn_w,
                ffn_dn_sc,
                ffn_gu_sg,
                ffn_dn_sg,
                ffn_sgu_w,
                ffn_sgu_sc,
                ffn_sdn_w,
                ffn_sdn_sc,
                ffn_gu_sg,
                ffn_dn_sg,
                ffn_sgate_w,
                res_buf,
                0,
                0,
                Int32(m_tokens),
                Int32(h),
                Int32(ffn_inter),
                Int32(ffn_sh_inter),
                Int32(ffn_n_exp),
                Int32(ffn_top_k),
                ffn_rmode,
                ffn_renorm,
                route_scale if route_scale != Float32(0.0) else Float32(1.0),
                lin_fmt,
                ffn_act,
                g_cap,
                u_cap,
                Int32(eff_t),
            )
            if status != Int32(0):
                break
        else:
            status = _frontier_linear_m(
                lin_fmt, x_norm_immut, ffn_gu_w, ffn_gu_sc, ffn_gu_sg, gu_buf, m_tokens, 2 * ffn_inter, h, pool_ptr, eff_t
            )
            if status != Int32(0):
                break
            for m in range(m_tokens):
                _apply_act_mul_row(
                    gu_buf.unsafe_offset(m * 2 * ffn_inter),
                    gu_buf.unsafe_offset(m * 2 * ffn_inter + ffn_inter),
                    mid_buf.unsafe_offset(m * ffn_inter),
                    ffn_inter,
                    ffn_act,
                    g_cap,
                    u_cap,
                )
            status = _frontier_linear_m(
                lin_fmt,
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(mid_buf)),
                ffn_dn_w,
                ffn_dn_sc,
                ffn_dn_sg,
                res_buf,
                m_tokens,
                h,
                ffn_inter,
                pool_ptr,
                eff_t,
            )
            if status != Int32(0):
                break

        # 6. Residual add: x_in_out += res_buf.
        ri = 0
        while ri + 8 <= tot:
            x_in_out.unsafe_store[width=8](
                ri, x_in_out.unsafe_load[width=8](ri) + res_buf.unsafe_load[width=8](ri)
            )
            ri += 8
        while ri < tot:
            x_in_out.unsafe_store(ri, x_in_out.unsafe_load(ri) + res_buf.unsafe_load(ri))
            ri += 1

    # Final RMSNorm + lm_head + optional logit softcap.
    if status == Int32(0):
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

        if lm_fmt >= Int32(0) and lm_vocab > 0 and logits_out_addr != 0 and lm_packed_addr != 0:
            var out_rows = 1 if last_only else m_tokens
            var x_lm = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(x_in_out)).unsafe_offset(
                (m_tokens - 1) * h if last_only else 0
            )
            var logits_m = Pointer[Float32, MutAnyOrigin](unsafe_from_address=logits_out_addr)
            status = _frontier_linear_m(
                lm_fmt,
                x_lm,
                lm_packed_addr,
                lm_scales_addr,
                lm_signs_addr,
                logits_m,
                out_rows,
                lm_vocab,
                h,
                pool_ptr,
                eff_t,
            )
            if status == Int32(0) and softcap > Float32(0.0):
                var v_cap = SIMD[DType.float32, 8](softcap)
                var v_inv = SIMD[DType.float32, 8](Float32(1.0) / softcap)
                var n_log = out_rows * lm_vocab
                var i = 0
                while i + 8 <= n_log:
                    logits_m.unsafe_store[width=8](i, v_cap * _tanh_8(logits_m.unsafe_load[width=8](i) * v_inv))
                    i += 8
                while i < n_log:
                    logits_m.unsafe_store(i, softcap * _tanh_scalar(logits_m.unsafe_load(i) / softcap))
                    i += 1

    dealloc(tmp2_alloc^)
    dealloc(tmp1_alloc^)
    dealloc(mid_alloc^)
    dealloc(gu_alloc^)
    dealloc(attn_out_alloc^)
    dealloc(aux2_alloc^)
    dealloc(aux_alloc^)
    dealloc(qkv_alloc^)
    dealloc(res_alloc^)
    dealloc(x_norm_alloc^)
    dealloc(engram_alloc^)
    return status


comptime _F32_SIMD_W = 16 if CompilationTarget.has_avx512f() else 8


@always_inline
def _dot_f32_avx[o_a: Origin, o_b: Origin](
    a: Pointer[Float32, o_a],
    b: Pointer[Float32, o_b],
    n: Int,
) -> Float32:
    """Four-accumulator AVX-512 (width 16) or AVX2 (width 8) FP32 dot product."""
    comptime W = _F32_SIMD_W
    var acc0 = SIMD[DType.float32, W](0.0)
    var acc1 = SIMD[DType.float32, W](0.0)
    var acc2 = SIMD[DType.float32, W](0.0)
    var acc3 = SIMD[DType.float32, W](0.0)
    var i = 0
    while i + 4 * W <= n:
        acc0 += a.unsafe_load[width=W](i) * b.unsafe_load[width=W](i)
        acc1 += a.unsafe_load[width=W](i + W) * b.unsafe_load[width=W](i + W)
        acc2 += a.unsafe_load[width=W](i + 2 * W) * b.unsafe_load[width=W](i + 2 * W)
        acc3 += a.unsafe_load[width=W](i + 3 * W) * b.unsafe_load[width=W](i + 3 * W)
        i += 4 * W
    while i + W <= n:
        acc0 += a.unsafe_load[width=W](i) * b.unsafe_load[width=W](i)
        i += W
    var total = ((acc0 + acc1) + (acc2 + acc3)).reduce_add()
    while i < n:
        total += a.unsafe_load(i) * b.unsafe_load(i)
        i += 1
    return total


@always_inline
def _rmsnorm_rows_avx[o_x: Origin, o_w: Origin, m_y: MutOrigin](
    x: Pointer[Float32, o_x],
    weight: Pointer[Float32, o_w],
    out_y: Pointer[Float32, m_y],
    rows: Int,
    cols: Int,
    eps: Float32,
    weight_offset: Float32,
):
    """AVX-512/AVX2 4-accumulator RMSNorm supporting optional weight_offset."""
    comptime W = _F32_SIMD_W
    var inv_cols = Float32(1.0) / Float32(cols)
    var v_woff = SIMD[DType.float32, W](weight_offset)
    for r in range(rows):
        var xr = x.unsafe_offset(r * cols)
        var yr = out_y.unsafe_offset(r * cols)
        var a0 = SIMD[DType.float32, W](0.0)
        var a1 = SIMD[DType.float32, W](0.0)
        var a2 = SIMD[DType.float32, W](0.0)
        var a3 = SIMD[DType.float32, W](0.0)
        var c = 0
        while c + 4 * W <= cols:
            var v0 = xr.unsafe_load[width=W](c)
            var v1 = xr.unsafe_load[width=W](c + W)
            var v2 = xr.unsafe_load[width=W](c + 2 * W)
            var v3 = xr.unsafe_load[width=W](c + 3 * W)
            a0 += v0 * v0
            a1 += v1 * v1
            a2 += v2 * v2
            a3 += v3 * v3
            c += 4 * W
        while c + W <= cols:
            var v = xr.unsafe_load[width=W](c)
            a0 += v * v
            c += W
        var ss = ((a0 + a1) + (a2 + a3)).reduce_add()
        while c < cols:
            var v = xr.unsafe_load(c)
            ss += v * v
            c += 1
        var rstd = Float32(1.0) / sqrt(ss * inv_cols + eps)
        var vr = SIMD[DType.float32, W](rstd)
        c = 0
        while c + 4 * W <= cols:
            yr.unsafe_store[width=W](
                c, xr.unsafe_load[width=W](c) * vr * (weight.unsafe_load[width=W](c) + v_woff)
            )
            yr.unsafe_store[width=W](
                c + W,
                xr.unsafe_load[width=W](c + W) * vr * (weight.unsafe_load[width=W](c + W) + v_woff),
            )
            yr.unsafe_store[width=W](
                c + 2 * W,
                xr.unsafe_load[width=W](c + 2 * W) * vr * (weight.unsafe_load[width=W](c + 2 * W) + v_woff),
            )
            yr.unsafe_store[width=W](
                c + 3 * W,
                xr.unsafe_load[width=W](c + 3 * W) * vr * (weight.unsafe_load[width=W](c + 3 * W) + v_woff),
            )
            c += 4 * W
        while c + W <= cols:
            yr.unsafe_store[width=W](
                c, xr.unsafe_load[width=W](c) * vr * (weight.unsafe_load[width=W](c) + v_woff)
            )
            c += W
        while c < cols:
            yr.unsafe_store(c, xr.unsafe_load(c) * rstd * (weight.unsafe_load(c) + weight_offset))
            c += 1


@fieldwise_init
struct _NormHeadArgmaxChunkTask(ParallelRangeTask):
    """Fused vocab-chunked FP32 lm_head GEMV/GEMM + optional bias/softcap + streaming argmax."""

    var x_addr: Int
    var w_addr: Int
    var bias_addr: Int
    var logits_addr: Int
    var pvals_addr: Int
    var pidxs_addr: Int
    var m_tokens: Int
    var vocab_size: Int
    var hidden_dim: Int
    var chunk_rows: Int
    var softcap: Float32
    var want_argmax: Bool

    def run(self, c_start: Int, c_end: Int):
        comptime W = _F32_SIMD_W
        var x = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.x_addr)
        var w = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.w_addr)
        var has_bias = self.bias_addr != 0
        var bias = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.bias_addr)
        var write_logits = self.logits_addr != 0
        var logits = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.logits_addr)
        var pvals = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.pvals_addr)
        var pidxs = Pointer[Int32, MutAnyOrigin](unsafe_from_address=self.pidxs_addr)
        var m = self.m_tokens
        var v = self.vocab_size
        var k = self.hidden_dim
        var use_cap = self.softcap > Float32(0.0)
        var inv_cap = (Float32(1.0) / self.softcap) if use_cap else Float32(0.0)

        for cid in range(c_start, c_end):
            var r0 = cid * self.chunk_rows
            if r0 >= v:
                continue
            var r1 = r0 + self.chunk_rows
            if r1 > v:
                r1 = v

            if m == 1:
                var best_v = Float32(-3.4028235e38)
                var best_i = Int32(-1)
                var r = r0
                # 4-row unrolled AVX-512/AVX2 GEMV reusing x across 4 vocab rows.
                while r + 4 <= r1:
                    var w0 = w.unsafe_offset((r + 0) * k)
                    var w1 = w.unsafe_offset((r + 1) * k)
                    var w2 = w.unsafe_offset((r + 2) * k)
                    var w3 = w.unsafe_offset((r + 3) * k)
                    var a0 = SIMD[DType.float32, W](0.0)
                    var a1 = SIMD[DType.float32, W](0.0)
                    var a2 = SIMD[DType.float32, W](0.0)
                    var a3 = SIMD[DType.float32, W](0.0)
                    var i = 0
                    while i + W <= k:
                        var xv = x.unsafe_load[width=W](i)
                        a0 += xv * w0.unsafe_load[width=W](i)
                        a1 += xv * w1.unsafe_load[width=W](i)
                        a2 += xv * w2.unsafe_load[width=W](i)
                        a3 += xv * w3.unsafe_load[width=W](i)
                        i += W
                    var s0 = a0.reduce_add()
                    var s1 = a1.reduce_add()
                    var s2 = a2.reduce_add()
                    var s3 = a3.reduce_add()
                    while i < k:
                        var xv = x.unsafe_load(i)
                        s0 += xv * w0.unsafe_load(i)
                        s1 += xv * w1.unsafe_load(i)
                        s2 += xv * w2.unsafe_load(i)
                        s3 += xv * w3.unsafe_load(i)
                        i += 1
                    if has_bias:
                        s0 += bias.unsafe_load(r + 0)
                        s1 += bias.unsafe_load(r + 1)
                        s2 += bias.unsafe_load(r + 2)
                        s3 += bias.unsafe_load(r + 3)
                    if use_cap:
                        s0 = self.softcap * _tanh_scalar(s0 * inv_cap)
                        s1 = self.softcap * _tanh_scalar(s1 * inv_cap)
                        s2 = self.softcap * _tanh_scalar(s2 * inv_cap)
                        s3 = self.softcap * _tanh_scalar(s3 * inv_cap)
                    if write_logits:
                        logits.unsafe_store(r + 0, s0)
                        logits.unsafe_store(r + 1, s1)
                        logits.unsafe_store(r + 2, s2)
                        logits.unsafe_store(r + 3, s3)
                    if self.want_argmax:
                        if best_i < Int32(0) or s0 > best_v:
                            best_v = s0
                            best_i = Int32(r + 0)
                        if s1 > best_v:
                            best_v = s1
                            best_i = Int32(r + 1)
                        if s2 > best_v:
                            best_v = s2
                            best_i = Int32(r + 2)
                        if s3 > best_v:
                            best_v = s3
                            best_i = Int32(r + 3)
                    r += 4

                while r < r1:
                    var s = _dot_f32_avx(x, w.unsafe_offset(r * k), k)
                    if has_bias:
                        s += bias.unsafe_load(r)
                    if use_cap:
                        s = self.softcap * _tanh_scalar(s * inv_cap)
                    if write_logits:
                        logits.unsafe_store(r, s)
                    if self.want_argmax and (best_i < Int32(0) or s > best_v):
                        best_v = s
                        best_i = Int32(r)
                    r += 1

                if self.want_argmax:
                    pvals.unsafe_store(cid, best_v)
                    pidxs.unsafe_store(cid, best_i)
                continue

            # Batched path (2 <= m <= 8): stream each weight row across all m tokens.
            var bv = stack_allocation[8, Float32]()
            var bi = stack_allocation[8, Int32]()
            for mt in range(m):
                bv.unsafe_store(mt, Float32(-3.4028235e38))
                bi.unsafe_store(mt, Int32(-1))

            for r in range(r0, r1):
                var wr = w.unsafe_offset(r * k)
                var bval = bias.unsafe_load(r) if has_bias else Float32(0.0)
                var mt = 0
                while mt + 4 <= m:
                    var x0 = x.unsafe_offset((mt + 0) * k)
                    var x1 = x.unsafe_offset((mt + 1) * k)
                    var x2 = x.unsafe_offset((mt + 2) * k)
                    var x3 = x.unsafe_offset((mt + 3) * k)
                    var a0 = SIMD[DType.float32, W](0.0)
                    var a1 = SIMD[DType.float32, W](0.0)
                    var a2 = SIMD[DType.float32, W](0.0)
                    var a3 = SIMD[DType.float32, W](0.0)
                    var i = 0
                    while i + W <= k:
                        var wv = wr.unsafe_load[width=W](i)
                        a0 += x0.unsafe_load[width=W](i) * wv
                        a1 += x1.unsafe_load[width=W](i) * wv
                        a2 += x2.unsafe_load[width=W](i) * wv
                        a3 += x3.unsafe_load[width=W](i) * wv
                        i += W
                    var s0 = a0.reduce_add()
                    var s1 = a1.reduce_add()
                    var s2 = a2.reduce_add()
                    var s3 = a3.reduce_add()
                    while i < k:
                        var wv = wr.unsafe_load(i)
                        s0 += x0.unsafe_load(i) * wv
                        s1 += x1.unsafe_load(i) * wv
                        s2 += x2.unsafe_load(i) * wv
                        s3 += x3.unsafe_load(i) * wv
                        i += 1
                    s0 += bval
                    s1 += bval
                    s2 += bval
                    s3 += bval
                    if use_cap:
                        s0 = self.softcap * _tanh_scalar(s0 * inv_cap)
                        s1 = self.softcap * _tanh_scalar(s1 * inv_cap)
                        s2 = self.softcap * _tanh_scalar(s2 * inv_cap)
                        s3 = self.softcap * _tanh_scalar(s3 * inv_cap)
                    if write_logits:
                        logits.unsafe_store((mt + 0) * v + r, s0)
                        logits.unsafe_store((mt + 1) * v + r, s1)
                        logits.unsafe_store((mt + 2) * v + r, s2)
                        logits.unsafe_store((mt + 3) * v + r, s3)
                    if self.want_argmax:
                        if bi.unsafe_load(mt + 0) < Int32(0) or s0 > bv.unsafe_load(mt + 0):
                            bv.unsafe_store(mt + 0, s0)
                            bi.unsafe_store(mt + 0, Int32(r))
                        if bi.unsafe_load(mt + 1) < Int32(0) or s1 > bv.unsafe_load(mt + 1):
                            bv.unsafe_store(mt + 1, s1)
                            bi.unsafe_store(mt + 1, Int32(r))
                        if bi.unsafe_load(mt + 2) < Int32(0) or s2 > bv.unsafe_load(mt + 2):
                            bv.unsafe_store(mt + 2, s2)
                            bi.unsafe_store(mt + 2, Int32(r))
                        if bi.unsafe_load(mt + 3) < Int32(0) or s3 > bv.unsafe_load(mt + 3):
                            bv.unsafe_store(mt + 3, s3)
                            bi.unsafe_store(mt + 3, Int32(r))
                    mt += 4

                while mt < m:
                    var s = _dot_f32_avx(x.unsafe_offset(mt * k), wr, k) + bval
                    if use_cap:
                        s = self.softcap * _tanh_scalar(s * inv_cap)
                    if write_logits:
                        logits.unsafe_store(mt * v + r, s)
                    if self.want_argmax:
                        if bi.unsafe_load(mt) < Int32(0) or s > bv.unsafe_load(mt):
                            bv.unsafe_store(mt, s)
                            bi.unsafe_store(mt, Int32(r))
                    mt += 1

            if self.want_argmax:
                var base = cid * m
                for mt in range(m):
                    pvals.unsafe_store(base + mt, bv.unsafe_load(mt))
                    pidxs.unsafe_store(base + mt, bi.unsafe_load(mt))


def cpu_norm_head_argmax_f32_impl(
    hidden: Pointer[Float32, ImmutAnyOrigin],
    norm_w_addr: Int,
    lm_head_w: Pointer[Float32, ImmutAnyOrigin],
    lm_head_bias_addr: Int,
    logits_out_addr: Int,
    argmax_out_addr: Int,
    m_tokens_i32: Int32,
    hidden_dim_i32: Int32,
    vocab_size_i32: Int32,
    rms_eps: Float32,
    weight_offset: Float32,
    softcap: Float32,
    n_threads_i32: Int32,
) -> Int32:
    """Fused AVX-512/AVX2 RMSNorm + FP32 lm_head + optional softcap + streaming greedy argmax."""
    var m_tokens = Int(m_tokens_i32)
    var h = Int(hidden_dim_i32)
    var vocab_size = Int(vocab_size_i32)
    if m_tokens <= 0 or h <= 0 or vocab_size <= 0:
        return Int32(-1)
    if Int(hidden) == 0 or Int(lm_head_w) == 0:
        return Int32(-2)
    var want_logits = logits_out_addr != 0
    var want_argmax = argmax_out_addr != 0
    if not want_logits and not want_argmax:
        return Int32(0)

    var n_req = Int(n_threads_i32)
    var eff_t = n_req if n_req > 0 else default_num_threads()
    var pool_ptr = hrq_get_pool_ptr(eff_t) if (eff_t > 1 and vocab_size >= 128) else 0

    var chunk_rows = vocab_size
    var n_chunks = 1
    if pool_ptr != 0 and eff_t > 1 and vocab_size >= 128:
        var target_chunks = eff_t * 4
        chunk_rows = (vocab_size + target_chunks - 1) // target_chunks
        if chunk_rows < 64:
            chunk_rows = 64
        elif chunk_rows > 1024:
            chunk_rows = 1024
        n_chunks = (vocab_size + chunk_rows - 1) // chunk_rows

    var max_mb = 8 if m_tokens >= 8 else m_tokens
    var x_norm_alloc = alloc(
        Layout[Float32, alignment=ALIGN_64](count=(max_mb * h) if norm_w_addr != 0 else 1)
    )
    var x_norm = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x_norm_alloc.unsafe_ptr()))

    var p_count = (n_chunks * max_mb) if want_argmax else 1
    var pvals_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=p_count))
    var pidxs_alloc = alloc(Layout[Int32, alignment=ALIGN_64](count=p_count))
    var pvals = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(pvals_alloc.unsafe_ptr()))
    var pidxs = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(pidxs_alloc.unsafe_ptr()))
    var argmax_out = Pointer[Int32, MutAnyOrigin](unsafe_from_address=argmax_out_addr)

    var m0 = 0
    while m0 < m_tokens:
        var mb = m_tokens - m0
        if mb > 8:
            mb = 8
        var x_src = hidden.unsafe_offset(m0 * h)
        var x_eff_addr = Int(x_src)
        if norm_w_addr != 0:
            _rmsnorm_rows_avx(
                x_src,
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=norm_w_addr),
                x_norm,
                mb,
                h,
                rms_eps,
                weight_offset,
            )
            x_eff_addr = Int(x_norm)

        var log_off_addr = (
            Int(Pointer[Float32, MutAnyOrigin](unsafe_from_address=logits_out_addr).unsafe_offset(m0 * vocab_size))
            if want_logits
            else 0
        )

        var task = _NormHeadArgmaxChunkTask(
            x_eff_addr,
            Int(lm_head_w),
            lm_head_bias_addr,
            log_off_addr,
            Int(pvals),
            Int(pidxs),
            mb,
            vocab_size,
            h,
            chunk_rows,
            softcap,
            want_argmax,
        )
        if pool_ptr != 0 and n_chunks > 1:
            var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
            pool[].parallel_for_steal(n_chunks, 1, task, max_threads=eff_t, min_items=2)
        else:
            task.run(0, n_chunks)

        if want_argmax:
            for mt in range(mb):
                var bv = pvals.unsafe_load(mt)
                var bi = pidxs.unsafe_load(mt)
                for cid in range(1, n_chunks):
                    var cv = pvals.unsafe_load(cid * mb + mt)
                    var ci = pidxs.unsafe_load(cid * mb + mt)
                    if cv > bv or (cv == bv and ci < bi):
                        bv = cv
                        bi = ci
                argmax_out.unsafe_store(m0 + mt, bi)

        m0 += mb

    dealloc(pidxs_alloc^)
    dealloc(pvals_alloc^)
    dealloc(x_norm_alloc^)
    return Int32(0)


def cpu_decode_step_fused_impl(
    embed_weight: Pointer[Float32, ImmutAnyOrigin],
    embed_vocab_i32: Int32,
    start_token_id: Int64,
    pos_start_i32: Int32,
    n_steps_i32: Int32,
    eos_token_ids_addr: Int,
    n_eos_i32: Int32,
    layer_descs: Pointer[Int64, ImmutAnyOrigin],
    layer_f32_params: Pointer[Float32, ImmutAnyOrigin],
    global_cfg: Pointer[Int64, ImmutAnyOrigin],
    global_f32: Pointer[Float32, ImmutAnyOrigin],
    out_token_ids: Pointer[Int64, MutAnyOrigin],
    out_n_emitted: Pointer[Int32, MutAnyOrigin],
    out_last_logits_addr: Int,
) -> Int32:
    """Zero-Python-overhead autoregressive frontier decode loop (embed -> layers -> norm -> head -> argmax)."""
    if (
        Int(embed_weight) == 0
        or Int(layer_descs) == 0
        or Int(layer_f32_params) == 0
        or Int(global_cfg) == 0
        or Int(global_f32) == 0
        or Int(out_token_ids) == 0
        or Int(out_n_emitted) == 0
    ):
        return Int32(-2)

    var h = Int(global_cfg.unsafe_load(2))
    var max_seq = Int(global_cfg.unsafe_load(4))
    var n_threads = Int(global_cfg.unsafe_load(5))
    var final_norm_w_addr = Int(global_cfg.unsafe_load(6))
    var lm_fmt = Int32(global_cfg.unsafe_load(7))
    var lm_vocab = Int(global_cfg.unsafe_load(8))
    var lm_packed_addr = Int(global_cfg.unsafe_load(9))
    var rms_eps = global_f32.unsafe_load(0)
    var softcap = global_f32.unsafe_load(1)

    var n_steps = Int(n_steps_i32)
    var pos_start = Int(pos_start_i32)
    var n_eos = Int(n_eos_i32)
    var embed_vocab = Int(embed_vocab_i32) if Int(embed_vocab_i32) > 0 else lm_vocab

    if h <= 0 or lm_vocab <= 0 or max_seq <= 0 or n_steps < 0 or pos_start < 0 or lm_packed_addr == 0:
        return Int32(-1)
    if n_steps == 0 or pos_start >= max_seq:
        out_n_emitted.unsafe_store(0, Int32(0))
        return Int32(0)

    var local_cfg = stack_allocation[24, Int64]()
    for i in range(24):
        local_cfg.unsafe_store(i, global_cfg.unsafe_load(i))
    local_cfg.unsafe_store(0, Int64(1))
    local_cfg.unsafe_store(12, Int64(0))

    var use_fused_f32_head = lm_fmt == Int32(0)
    if use_fused_f32_head:
        local_cfg.unsafe_store(6, Int64(0))
        local_cfg.unsafe_store(7, Int64(-1))

    var hidden_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=h))
    var hidden_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(hidden_alloc.unsafe_ptr()))
    var hrq_logits_alloc = alloc(
        Layout[Float32, alignment=ALIGN_64](
            count=lm_vocab if (not use_fused_f32_head and out_last_logits_addr == 0) else 1
        )
    )
    var hrq_logits_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(hrq_logits_alloc.unsafe_ptr()))

    var cur_tok_slot = stack_allocation[1, Int64]()
    var argmax_slot = stack_allocation[1, Int32]()
    comptime W = _F32_SIMD_W

    var cur_tok = start_token_id
    var emitted = 0
    var status = Int32(0)

    for step in range(n_steps):
        var cur_pos = pos_start + step
        if cur_pos >= max_seq:
            break
        if cur_tok < Int64(0) or (embed_vocab > 0 and Int(cur_tok) >= embed_vocab):
            status = Int32(-5)
            break

        # SIMD embedding row gather into aligned scratch buffer.
        var emb_row = embed_weight.unsafe_offset(Int(cur_tok) * h)
        var d = 0
        while d + W <= h:
            hidden_buf.unsafe_store[width=W](d, emb_row.unsafe_load[width=W](d))
            d += W
        while d < h:
            hidden_buf.unsafe_store(d, emb_row.unsafe_load(d))
            d += 1

        cur_tok_slot.unsafe_store(0, cur_tok)
        local_cfg.unsafe_store(3, Int64(cur_pos))

        var next_tok = Int64(0)
        if use_fused_f32_head:
            status = cpu_forward_frontier_layers_m_impl(
                hidden_buf,
                Int(cur_tok_slot),
                layer_descs,
                layer_f32_params,
                Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=Int(local_cfg)),
                global_f32,
                0,
            )
            if status != Int32(0):
                break
            status = cpu_norm_head_argmax_f32_impl(
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(hidden_buf)),
                final_norm_w_addr,
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=lm_packed_addr),
                0,
                out_last_logits_addr,
                Int(argmax_slot),
                Int32(1),
                Int32(h),
                Int32(lm_vocab),
                rms_eps,
                Float32(0.0),
                softcap,
                Int32(n_threads),
            )
            if status != Int32(0):
                break
            next_tok = Int64(argmax_slot.unsafe_load(0))
        else:
            var l_addr = out_last_logits_addr if out_last_logits_addr != 0 else Int(hrq_logits_buf)
            status = cpu_forward_frontier_layers_m_impl(
                hidden_buf,
                Int(cur_tok_slot),
                layer_descs,
                layer_f32_params,
                Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=Int(local_cfg)),
                global_f32,
                l_addr,
            )
            if status != Int32(0):
                break
            next_tok = Int64(
                cpu_argmax_f32_simd(
                    Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=l_addr),
                    lm_vocab,
                )
            )

        out_token_ids.unsafe_store(emitted, next_tok)
        emitted += 1
        cur_tok = next_tok

        if eos_token_ids_addr != 0 and n_eos > 0:
            var eos_p = Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=eos_token_ids_addr)
            var hit_eos = False
            for ei in range(n_eos):
                if eos_p.unsafe_load(ei) == next_tok:
                    hit_eos = True
                    break
            if hit_eos:
                break

    out_n_emitted.unsafe_store(0, Int32(emitted))
    dealloc(hrq_logits_alloc^)
    dealloc(hidden_alloc^)
    return status


