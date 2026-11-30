"""C-ABI shared library exports for MATE (Memory-Aligned Trellis Engine, pure Apache-2.0 Mojo 1.2 core)."""
from std.ffi import external_call
from std.math import cos, pow, sin, sqrt
from std.memory import Pointer, stack_allocation
from std.sys.info import CompilationTarget, size_of
from hadamard import fwht_rows_inplace, signed_fwht_rows
from cptc import cptc_decode_tile_f32, cptc_decode_tile_i8, cptc_encode_tiles
from gemm import (
    trellis_linear_forward_f32,
    trellis_linear_forward_i8,
    trellis_linear_backward_dx,
)
from fused_ops import (
    rmsnorm_forward,
    rmsnorm_backward,
    rope_apply,
    swiglu_forward,
    swiglu_backward,
    chunked_cross_entropy_fwd_bwd,
)
from isoquant import (
    isoquant_rotate_inplace,
    isoquant_pack_3bit,
    isoquant_decode_attention,
)
from e8_kv import e8_decode_attention_f32
from runtime import (
    ASYNC_RING_CAP,
    CpuDecodeArena,
    CpuThreadPool,
    _next_pow2_min64,
    async_spin_pool_create,
    async_spin_pool_destroy,
    cpu_fsm_mask_logits,
    cpu_fused_qk_norm_rope_r4_pack,
    cpu_fused_residual_rmsnorm_fwht_i16_xsum,
    cpu_fused_swiglu_fwht_i16_xsum,
    cpu_suffix_propose,
)
from cptc_ih4_cpu import (
    build_ih4_pair_u7_lut,
    build_ih4_quad_u7_lut,
    cptc_tqir_decode_tile_i8_simd,
    cptc_tqir_gemv_simd,
    fwht_quant_i16_xsum,
    ih4_cpu_gemv_direct,
    ih4_cpu_gemv_r8_parallel,
    ih4_cpu_gemv_r8_pool,
    ih4_cpu_gemv_r8_preq,
    ih4_cpu_gemv_u7_pool,
    ih4_cpu_gemv_u7_preq,
    ih4_decode_tile_f32,
    repack_cptc_r8_k_interleaved,
    repack_cptc_r8_size,
    repack_cptc_u7_row_size,
    repack_cptc_u7_rows,
)
from cpu_decode import (
    cpu_argmax_f32_simd,
    cpu_decode_step_fused_impl,
    cpu_forward_frontier_layers_m_impl,
    cpu_forward_layers_hrq_m_impl,
    cpu_gdn_step_m_impl,
    cpu_inkling_attn_m_impl,
    cpu_inkling_dyn_conv4_impl,
    cpu_inkling_loop_ctrl_impl,
    cpu_moe_route_and_ffn_m_impl,
    cpu_norm_head_argmax_f32_impl,
    cpu_r4kv_decode_attn_m,
    cpu_r4kv_decode_attn_m_pool,
    cpu_rmsnorm_f32_fast,
    cpu_suffix_speculate_step,
)
from hrq_cpu import (
    hrq_dequant_f32,
    hrq_gemv_pool_impl,
    hrq_moe_cold_experts_pool_impl,
    hrq_moe_poll,
    hrq_moe_submit_async,
    hrq_moe_wait,
    hrq_repack,
    hrq_repacked_nbytes,
    hrq_scales_nbytes,
)
from engram_cpu import (
    engram_encode_ngq2_rows,
    engram_format_row_stride,
    engram_gather_decode_bf16,
    engram_gather_decode_f32,
    engram_hash_ngrams,
    engram_ngq2_row_stride,
)


@export("mate_fwht_rows")
def mate_fwht_rows(
    data: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    block_size: Int,
) abi("C"):
    fwht_rows_inplace(data, rows, cols, block_size)


@export("mate_signed_fwht_rows")
def mate_signed_fwht_rows(
    src: Pointer[Float32, ImmutAnyOrigin],
    signs: Pointer[Int8, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    block_size: Int,
    inverse: Int,
) abi("C"):
    signed_fwht_rows(src, signs, dst, rows, cols, block_size, inverse != 0)


@export("mate_cptc_encode_tiles")
def mate_cptc_encode_tiles(
    weights: Pointer[Float32, ImmutAnyOrigin],
    lut: Pointer[Float32, ImmutAnyOrigin],
    packed_out: Pointer[UInt8, MutAnyOrigin],
    scales_out: Pointer[Float32, MutAnyOrigin],
    num_tiles: Int,
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    beam_width: Int,
) abi("C"):
    cptc_encode_tiles(
        weights, lut, packed_out, scales_out,
        num_tiles, tile_len, bits, trellis_depth, UInt16(a0), UInt16(a1), beam_width,
    )


@export("mate_cptc_decode_tiles_f32")
def mate_cptc_decode_tiles_f32(
    packed: Pointer[UInt8, ImmutAnyOrigin],
    scales: Pointer[Float32, ImmutAnyOrigin],
    lut: Pointer[Float32, ImmutAnyOrigin],
    out_buf: Pointer[Float32, MutAnyOrigin],
    num_tiles: Int,
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
) abi("C"):
    var bytes_per_tile = (tile_len * bits + 7) >> 3
    var inv_sc = lut.unsafe_load(0)
    if inv_sc > Float32(0.0):
        for t in range(num_tiles):
            ih4_decode_tile_f32(
                packed.unsafe_offset(t * bytes_per_tile),
                out_buf.unsafe_offset(t * tile_len),
                tile_len,
                bits,
                trellis_depth,
                UInt16(a0),
                UInt16(a1),
                scales.unsafe_load(t),
                inv_sc,
            )
        return
    for t in range(num_tiles):
        cptc_decode_tile_f32(
            packed.unsafe_offset(t * bytes_per_tile),
            lut,
            out_buf.unsafe_offset(t * tile_len),
            tile_len,
            bits,
            trellis_depth,
            UInt16(a0),
            UInt16(a1),
            scales.unsafe_load(t),
        )


@export("mate_cptc_decode_tiles_i8")
def mate_cptc_decode_tiles_i8(
    packed: Pointer[UInt8, ImmutAnyOrigin],
    lut_i8: Pointer[Int8, ImmutAnyOrigin],
    out_buf: Pointer[Int8, MutAnyOrigin],
    num_tiles: Int,
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
) abi("C"):
    var bytes_per_tile = (tile_len * bits + 7) >> 3
    for t in range(num_tiles):
        cptc_decode_tile_i8(
            packed.unsafe_offset(t * bytes_per_tile),
            lut_i8,
            out_buf.unsafe_offset(t * tile_len),
            tile_len,
            bits,
            trellis_depth,
            UInt16(a0),
            UInt16(a1),
        )


@export("mate_trellis_linear_fwd_f32")
def mate_trellis_linear_fwd_f32(
    x: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_f32: Pointer[Float32, ImmutAnyOrigin],
    signs_in: Pointer[Int8, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    subspace_dim: Int,
) abi("C"):
    var inv_sc = lut_f32.unsafe_load(0)
    if inv_sc > Float32(0.0):
        ih4_cpu_gemv_direct(
            x, packed_w, tile_scales, signs_in, y_out,
            batch_m, out_n, in_k, bits, trellis_depth,
            UInt16(a0), UInt16(a1), inv_sc, subspace_dim,
        )
        return
    trellis_linear_forward_f32(
        x, packed_w, tile_scales, lut_f32, signs_in, y_out,
        batch_m, out_n, in_k, bits, trellis_depth, UInt16(a0), UInt16(a1), subspace_dim,
    )


@export("mate_trellis_linear_fwd_i8")
def mate_trellis_linear_fwd_i8(
    x: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_i8: Pointer[Int8, ImmutAnyOrigin],
    lut_i8_scale: Float32,
    signs_in: Pointer[Int8, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    subspace_dim: Int,
) abi("C"):
    trellis_linear_forward_i8(
        x, packed_w, tile_scales, lut_i8, lut_i8_scale, signs_in, y_out,
        batch_m, out_n, in_k, bits, trellis_depth, UInt16(a0), UInt16(a1), subspace_dim,
    )


@export("mate_trellis_linear_bwd_dx")
def mate_trellis_linear_bwd_dx(
    dy: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_f32: Pointer[Float32, ImmutAnyOrigin],
    signs_in: Pointer[Int8, ImmutAnyOrigin],
    dx_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    subspace_dim: Int,
) abi("C"):
    trellis_linear_backward_dx(
        dy, packed_w, tile_scales, lut_f32, signs_in, dx_out,
        batch_m, out_n, in_k, bits, trellis_depth, UInt16(a0), UInt16(a1), subspace_dim,
    )


@export("mate_rmsnorm_fwd")
def mate_rmsnorm_fwd(
    x: Pointer[Float32, ImmutAnyOrigin],
    weight: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    rstd_out: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    eps: Float32,
) abi("C"):
    rmsnorm_forward(x, weight, out_y, rstd_out, rows, cols, eps)


@export("mate_rmsnorm_bwd")
def mate_rmsnorm_bwd(
    dy: Pointer[Float32, ImmutAnyOrigin],
    x: Pointer[Float32, ImmutAnyOrigin],
    weight: Pointer[Float32, ImmutAnyOrigin],
    rstd: Pointer[Float32, ImmutAnyOrigin],
    dx_out: Pointer[Float32, MutAnyOrigin],
    dw_out: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
) abi("C"):
    rmsnorm_backward(dy, x, weight, rstd, dx_out, dw_out, rows, cols)


@export("mate_rope_apply")
def mate_rope_apply(
    x: Pointer[Float32, MutAnyOrigin],
    positions: Pointer[Int32, ImmutAnyOrigin],
    batch: Int,
    seq_len: Int,
    n_heads: Int,
    head_dim: Int,
    theta: Float32,
    inverse: Int,
) abi("C"):
    rope_apply(x, positions, batch, seq_len, n_heads, head_dim, theta, inverse != 0)


@export("mate_swiglu_fwd")
def mate_swiglu_fwd(
    gate: Pointer[Float32, ImmutAnyOrigin],
    up: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    swiglu_forward(gate, up, out_y, n)


@export("mate_swiglu_bwd")
def mate_swiglu_bwd(
    dy: Pointer[Float32, ImmutAnyOrigin],
    gate: Pointer[Float32, ImmutAnyOrigin],
    up: Pointer[Float32, ImmutAnyOrigin],
    dgate_out: Pointer[Float32, MutAnyOrigin],
    dup_out: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    swiglu_backward(dy, gate, up, dgate_out, dup_out, n)


@export("mate_chunked_ce_fwd_bwd")
def mate_chunked_ce_fwd_bwd(
    hidden: Pointer[Float32, ImmutAnyOrigin],
    lm_head_w: Pointer[Float32, ImmutAnyOrigin],
    targets: Pointer[Int64, ImmutAnyOrigin],
    d_hidden_out: Pointer[Float32, MutAnyOrigin],
    d_weight_out: Pointer[Float32, MutAnyOrigin],
    loss_out: Pointer[Float32, MutAnyOrigin],
    n_tokens: Int,
    hidden_dim: Int,
    vocab_size: Int,
    chunk_size: Int,
    ignore_index: Int64,
    compute_grad: Int,
) abi("C"):
    chunked_cross_entropy_fwd_bwd(
        hidden, lm_head_w, targets, d_hidden_out, d_weight_out, loss_out,
        n_tokens, hidden_dim, vocab_size, chunk_size, ignore_index, compute_grad != 0,
    )


@export("mate_isoquant_rotate")
def mate_isoquant_rotate(
    buf: Pointer[Float32, MutAnyOrigin],
    quats: Pointer[Float32, ImmutAnyOrigin],
    dim: Int,
    inverse: Int,
) abi("C"):
    isoquant_rotate_inplace(buf, quats, dim, inverse != 0)


@export("mate_isoquant_pack_3bit")
def mate_isoquant_pack_3bit(
    src: Pointer[Float32, ImmutAnyOrigin],
    quats: Pointer[Float32, ImmutAnyOrigin],
    codebook: Pointer[Float32, ImmutAnyOrigin],
    packed_out: Pointer[UInt8, MutAnyOrigin],
    scales_out: Pointer[Float32, MutAnyOrigin],
    n_vecs: Int,
    dim: Int,
) abi("C"):
    isoquant_pack_3bit(src, quats, codebook, packed_out, scales_out, n_vecs, dim)


@export("mate_isoquant_decode_attn")
def mate_isoquant_decode_attn(
    q: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_scales: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_scales: Pointer[Float32, ImmutAnyOrigin],
    quats_k: Pointer[Float32, ImmutAnyOrigin],
    quats_v: Pointer[Float32, ImmutAnyOrigin],
    codebook: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    seq_len: Int,
    dim: Int,
    attn_scale: Float32,
) abi("C"):
    isoquant_decode_attention(
        q, k_packed, k_scales, v_packed, v_scales, quats_k, quats_v, codebook, out_y,
        seq_len, dim, attn_scale,
    )


@export("mate_e8_decode_attn_f32")
def mate_e8_decode_attn_f32(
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


@always_inline
def _immut[T: AnyType, m: MutOrigin](p: Pointer[T, m]) -> Pointer[T, ImmutAnyOrigin]:
    return Pointer[T, ImmutAnyOrigin](unsafe_from_address=Int(p))


@always_inline
def _add_bias_rows(
    y_out: Pointer[Float32, MutAnyOrigin],
    bias_addr: Int,
    m_tokens: Int,
    out_n: Int,
):
    if bias_addr == 0 or m_tokens <= 0 or out_n <= 0:
        return
    var bias = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=bias_addr)
    for m in range(m_tokens):
        var row = y_out.unsafe_offset(m * out_n)
        var c = 0
        while c + 8 <= out_n:
            row.unsafe_store[width=8](
                c, row.unsafe_load[width=8](c) + bias.unsafe_load[width=8](c)
            )
            c += 8
        while c < out_n:
            row.unsafe_store(c, row.unsafe_load(c) + bias.unsafe_load(c))
            c += 1


@always_inline
def _add_residual_inplace(
    hidden: Pointer[Float32, MutAnyOrigin],
    res: Pointer[Float32, ImmutAnyOrigin],
    m_tokens: Int,
    hidden_dim: Int,
):
    var n = m_tokens * hidden_dim
    var i = 0
    while i + 8 <= n:
        hidden.unsafe_store[width=8](
            i, hidden.unsafe_load[width=8](i) + res.unsafe_load[width=8](i)
        )
        i += 8
    while i < n:
        hidden.unsafe_store(i, hidden.unsafe_load(i) + res.unsafe_load(i))
        i += 1


@always_inline
def _fill_rope_cos_sin[mc: MutOrigin, ms: MutOrigin](
    cos_buf: Pointer[Float32, mc],
    sin_buf: Pointer[Float32, ms],
    start_pos: Int,
    m_tokens: Int,
    rope_dim: Int,
    rope_theta: Float32,
    interleaved: Bool,
):
    var half = rope_dim >> 1
    var theta_f64 = Float64(rope_theta)
    var inv_dim = Float64(1.0) / Float64(rope_dim)
    for mt in range(m_tokens):
        var pos = Float64(start_pos + mt)
        var c_row = cos_buf.unsafe_offset(mt * rope_dim)
        var s_row = sin_buf.unsafe_offset(mt * rope_dim)
        for i in range(half):
            var inv_freq = Float64(1.0) / pow(theta_f64, Float64(2 * i) * inv_dim)
            var angle = pos * inv_freq
            var cv = Float32(cos(angle))
            var sv = Float32(sin(angle))
            if not interleaved:
                c_row.unsafe_store(i, cv)
                c_row.unsafe_store(i + half, cv)
                s_row.unsafe_store(i, sv)
                s_row.unsafe_store(i + half, sv)
            else:
                var idx = i << 1
                c_row.unsafe_store(idx, cv)
                c_row.unsafe_store(idx + 1, cv)
                s_row.unsafe_store(idx, sv)
                s_row.unsafe_store(idx + 1, sv)


@always_inline
def _dispatch_ih4_u7_gemv(
    packed_u7: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    x_i16: Pointer[Int16, ImmutAnyOrigin],
    x_scales: Pointer[Float32, ImmutAnyOrigin],
    x_sum: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    quad2_lut_addr: Int,
    pair3_lut_addr: Int,
    pair4_lut_addr: Int,
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    inv_scale: Float32,
    subspace_dim: Int,
    pool_ptr: Int,
    num_threads: Int = 0,
):
    var q2 = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=quad2_lut_addr)
    var p3 = Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=pair3_lut_addr)
    var p4 = Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=pair4_lut_addr)
    if pool_ptr != 0:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        ih4_cpu_gemv_u7_pool(
            packed_u7,
            tile_scales,
            x_i16,
            x_scales,
            x_sum,
            y_out,
            q2,
            p3,
            p4,
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            pool[],
            a0,
            a1,
            inv_scale,
            subspace_dim,
            num_threads,
        )
    elif num_threads > 1:
        var pool = CpuThreadPool(num_threads)
        ih4_cpu_gemv_u7_pool(
            packed_u7,
            tile_scales,
            x_i16,
            x_scales,
            x_sum,
            y_out,
            q2,
            p3,
            p4,
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            pool,
            a0,
            a1,
            inv_scale,
            subspace_dim,
            num_threads,
        )
    else:
        ih4_cpu_gemv_u7_preq(
            packed_u7,
            tile_scales,
            x_i16,
            x_scales,
            x_sum,
            y_out,
            q2,
            p3,
            p4,
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            a0,
            a1,
            inv_scale,
            subspace_dim,
        )


@always_inline
def _dispatch_ih4_gemv(
    packed_r8: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    x_i16: Pointer[Int16, ImmutAnyOrigin],
    x_scales: Pointer[Float32, ImmutAnyOrigin],
    x_sum: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    inv_scale: Float32,
    subspace_dim: Int,
    pool_ptr: Int,
    num_threads: Int = 0,
    quad2_lut_addr: Int = 0,
    pair3_lut_addr: Int = 0,
    pair4_lut_addr: Int = 0,
):
    if quad2_lut_addr != 0 and trellis_depth == 10:
        _dispatch_ih4_u7_gemv(
            packed_r8,
            tile_scales,
            x_i16,
            x_scales,
            x_sum,
            y_out,
            quad2_lut_addr,
            pair3_lut_addr,
            pair4_lut_addr,
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            a0,
            a1,
            inv_scale,
            subspace_dim,
            pool_ptr,
            num_threads,
        )
        return
    if pool_ptr != 0:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        ih4_cpu_gemv_r8_pool(
            packed_r8,
            tile_scales,
            x_i16,
            x_scales,
            x_sum,
            y_out,
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            pool[],
            a0,
            a1,
            inv_scale,
            subspace_dim,
            num_threads,
        )
    elif num_threads > 1:
        ih4_cpu_gemv_r8_parallel(
            packed_r8,
            tile_scales,
            x_i16,
            x_scales,
            x_sum,
            y_out,
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            a0,
            a1,
            inv_scale,
            subspace_dim,
            num_threads,
        )
    else:
        ih4_cpu_gemv_r8_preq(
            packed_r8,
            tile_scales,
            x_i16,
            x_scales,
            x_sum,
            y_out,
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            a0,
            a1,
            inv_scale,
            subspace_dim,
        )


def _run_transformer_layer_m(
    hidden: Pointer[Float32, MutAnyOrigin],
    pending_res: Pointer[Float32, MutAnyOrigin],
    in_norm_w: Pointer[Float32, ImmutAnyOrigin],
    post_norm_w: Pointer[Float32, ImmutAnyOrigin],
    q_norm_w_addr: Int,
    k_norm_w_addr: Int,
    qkv_r8: Pointer[UInt8, ImmutAnyOrigin],
    qkv_ts: Pointer[Float32, ImmutAnyOrigin],
    qkv_signs: Pointer[Int8, ImmutAnyOrigin],
    qkv_bias_addr: Int,
    o_r8: Pointer[UInt8, ImmutAnyOrigin],
    o_ts: Pointer[Float32, ImmutAnyOrigin],
    o_signs: Pointer[Int8, ImmutAnyOrigin],
    o_bias_addr: Int,
    gu_r8: Pointer[UInt8, ImmutAnyOrigin],
    gu_ts: Pointer[Float32, ImmutAnyOrigin],
    gu_signs: Pointer[Int8, ImmutAnyOrigin],
    gu_bias_addr: Int,
    down_r8: Pointer[UInt8, ImmutAnyOrigin],
    down_ts: Pointer[Float32, ImmutAnyOrigin],
    down_signs: Pointer[Int8, ImmutAnyOrigin],
    down_bias_addr: Int,
    kv_k_packed: Pointer[UInt8, MutAnyOrigin],
    kv_k_scales: Pointer[Float16, MutAnyOrigin],
    kv_v_packed: Pointer[UInt8, MutAnyOrigin],
    kv_v_scales: Pointer[Float16, MutAnyOrigin],
    cos_cache_addr: Int,
    sin_cache_addr: Int,
    m_tokens: Int,
    start_pos: Int,
    max_seq_len: Int,
    hidden_dim: Int,
    q_dim: Int,
    kv_dim: Int,
    inter_dim: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    qkv_bits: Int,
    o_bits: Int,
    gu_bits: Int,
    down_bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    inv_scale: Float32,
    subspace_dim: Int,
    o_subspace_dim: Int,
    down_subspace_dim: Int,
    rms_eps: Float32,
    rope_theta: Float32,
    rope_interleaved: Bool,
    weight_offset: Float32,
    has_in_residual: Bool,
    pool_ptr: Int,
    arena_ptr: Int,
    quad2_lut_addr: Int = 0,
    pair3_lut_addr: Int = 0,
    pair4_lut_addr: Int = 0,
):
    var arena = Pointer[CpuDecodeArena, MutAnyOrigin](unsafe_from_address=arena_ptr)
    var x_i16 = arena[].x_i16()
    var x_scales = arena[].x_scales()
    var x_sum = arena[].x_sum()
    var qkv_f32 = arena[].qkv_f32()
    var q_rot = arena[].x_rot_f32()
    var attn_out_f32 = arena[].attn_out_f32()
    var gate_up_f32 = arena[].gate_up_f32()
    var mlp_i16 = arena[].mlp_mid_i16()
    var mlp_scales = arena[].mlp_mid_scales()
    var mlp_sum = arena[].mlp_mid_sum()

    var qkv_dim = q_dim + 2 * kv_dim
    var eff_rope_dim = rope_dim if rope_dim > 0 else head_dim
    var eff_o_sub = o_subspace_dim if o_subspace_dim > 0 else subspace_dim
    var eff_down_sub = down_subspace_dim if down_subspace_dim > 0 else subspace_dim
    var padded_hd = _next_pow2_min64(head_dim)

    # 1. Optional residual add (previous layer down_proj) + input RMSNorm + FWHT + Int16 quant + xsum.
    cpu_fused_residual_rmsnorm_fwht_i16_xsum(
        hidden,
        _immut(pending_res),
        in_norm_w,
        qkv_signs,
        x_i16,
        x_scales,
        x_sum,
        m_tokens,
        hidden_dim,
        subspace_dim,
        rms_eps,
        has_residual=has_in_residual,
        has_signs=True,
        weight_offset=weight_offset,
    )

    # 2. Fused QKV IH4 GEMV across M tokens.
    _dispatch_ih4_gemv(
        qkv_r8,
        qkv_ts,
        _immut(x_i16),
        _immut(x_scales),
        _immut(x_sum),
        qkv_f32,
        m_tokens,
        qkv_dim,
        hidden_dim,
        qkv_bits,
        trellis_depth,
        a0,
        a1,
        inv_scale,
        subspace_dim,
        pool_ptr,
        0,
        quad2_lut_addr,
        pair3_lut_addr,
        pair4_lut_addr,
    )
    _add_bias_rows(qkv_f32, qkv_bias_addr, m_tokens, qkv_dim)

    # 3. Fused Q/K RMSNorm + RoPE + FWHT + 4-bit R4KV pack.
    var cos_tmp = stack_allocation[8 * 256, Float32]()
    var sin_tmp = stack_allocation[8 * 256, Float32]()
    var cos_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=cos_cache_addr)
    var sin_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sin_cache_addr)
    var rope_base = 0
    if cos_cache_addr == 0 or sin_cache_addr == 0:
        _fill_rope_cos_sin(
            cos_tmp, sin_tmp, start_pos, m_tokens, eff_rope_dim, rope_theta, rope_interleaved
        )
        cos_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(cos_tmp))
        sin_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(sin_tmp))
        rope_base = start_pos

    var has_q_norm = q_norm_w_addr != 0
    var has_k_norm = k_norm_w_addr != 0
    var q_nw = Pointer[Float32, ImmutAnyOrigin](
        unsafe_from_address=q_norm_w_addr if has_q_norm else Int(in_norm_w)
    )
    var k_nw = Pointer[Float32, ImmutAnyOrigin](
        unsafe_from_address=k_norm_w_addr if has_k_norm else Int(in_norm_w)
    )

    cpu_fused_qk_norm_rope_r4_pack[DType.float16](
        _immut(qkv_f32),
        _immut(qkv_f32.unsafe_offset(q_dim)),
        _immut(qkv_f32.unsafe_offset(q_dim + kv_dim)),
        q_nw,
        k_nw,
        cos_ptr,
        sin_ptr,
        q_rot,
        kv_k_packed,
        kv_k_scales,
        kv_v_packed,
        kv_v_scales,
        start_pos,
        m_tokens,
        n_heads,
        n_kv_heads,
        head_dim,
        eff_rope_dim,
        max_seq_len,
        norm_eps=rms_eps,
        weight_offset=weight_offset,
        has_q_norm=has_q_norm,
        has_k_norm=has_k_norm,
        interleaved_rope=rope_interleaved,
        rotate_q=True,
        v_norm_eps=Float32(0.0),
        q_tok_stride=qkv_dim,
        k_tok_stride=qkv_dim,
        v_tok_stride=qkv_dim,
        rope_pos_base=rope_base,
    )

    # 4. Single-pass multi-token R4KV attention (direct quantize_out when head_dim aligns with o_sub).
    var direct_o_quant = (
        head_dim == padded_hd and head_dim >= eff_o_sub and (head_dim % eff_o_sub == 0)
    )
    var attn_scale = Float32(1.0) / sqrt(Float32(head_dim))
    var seq_len = start_pos + m_tokens

    if pool_ptr != 0:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        cpu_r4kv_decode_attn_m_pool[DType.float16](
            _immut(q_rot),
            _immut(kv_k_packed),
            _immut(kv_k_scales),
            _immut(kv_v_packed),
            _immut(kv_v_scales),
            attn_out_f32,
            x_i16,
            x_scales,
            x_sum,
            o_signs,
            n_heads,
            n_kv_heads,
            head_dim,
            seq_len,
            max_seq_len,
            m_tokens,
            attn_scale,
            pool[],
            q_is_rotated=True,
            skip_o_fwht=False,
            quantize_out=direct_o_quant,
            has_o_signs=True,
            o_subspace_dim=eff_o_sub,
        )
    else:
        cpu_r4kv_decode_attn_m[DType.float16](
            _immut(q_rot),
            _immut(kv_k_packed),
            _immut(kv_k_scales),
            _immut(kv_v_packed),
            _immut(kv_v_scales),
            attn_out_f32,
            x_i16,
            x_scales,
            x_sum,
            o_signs,
            n_heads,
            n_kv_heads,
            head_dim,
            seq_len,
            max_seq_len,
            m_tokens,
            attn_scale,
            q_is_rotated=True,
            skip_o_fwht=False,
            quantize_out=direct_o_quant,
            has_o_signs=True,
            o_subspace_dim=eff_o_sub,
            num_threads=1,
        )

    if not direct_o_quant:
        fwht_quant_i16_xsum(
            _immut(attn_out_f32),
            o_signs,
            x_i16,
            x_scales,
            x_sum,
            m_tokens,
            q_dim,
            eff_o_sub,
        )

    # 5. o_proj IH4 GEMV -> pending_res.
    _dispatch_ih4_gemv(
        o_r8,
        o_ts,
        _immut(x_i16),
        _immut(x_scales),
        _immut(x_sum),
        pending_res,
        m_tokens,
        hidden_dim,
        q_dim,
        o_bits,
        trellis_depth,
        a0,
        a1,
        inv_scale,
        eff_o_sub,
        pool_ptr,
        0,
        quad2_lut_addr,
        pair3_lut_addr,
        pair4_lut_addr,
    )
    _add_bias_rows(pending_res, o_bias_addr, m_tokens, hidden_dim)

    # 6. Fused residual add (hidden += o_proj) + post_attention RMSNorm + FWHT + quant + xsum.
    cpu_fused_residual_rmsnorm_fwht_i16_xsum(
        hidden,
        _immut(pending_res),
        post_norm_w,
        gu_signs,
        x_i16,
        x_scales,
        x_sum,
        m_tokens,
        hidden_dim,
        subspace_dim,
        rms_eps,
        has_residual=True,
        has_signs=True,
        weight_offset=weight_offset,
    )

    # 7. Fused Gate+Up IH4 GEMV -> gate_up_f32 [M, 2 * inter_dim].
    _dispatch_ih4_gemv(
        gu_r8,
        gu_ts,
        _immut(x_i16),
        _immut(x_scales),
        _immut(x_sum),
        gate_up_f32,
        m_tokens,
        2 * inter_dim,
        hidden_dim,
        gu_bits,
        trellis_depth,
        a0,
        a1,
        inv_scale,
        subspace_dim,
        pool_ptr,
        0,
        quad2_lut_addr,
        pair3_lut_addr,
        pair4_lut_addr,
    )
    _add_bias_rows(gate_up_f32, gu_bias_addr, m_tokens, 2 * inter_dim)

    # 8. Fused SwiGLU + signed FWHT + Int16 quant + xsum -> (mlp_i16, mlp_scales, mlp_sum).
    cpu_fused_swiglu_fwht_i16_xsum(
        _immut(gate_up_f32),
        _immut(gate_up_f32.unsafe_offset(inter_dim)),
        down_signs,
        mlp_i16,
        mlp_scales,
        mlp_sum,
        m_tokens,
        inter_dim,
        eff_down_sub,
        row_stride=2 * inter_dim,
        has_signs=True,
    )

    # 9. down_proj IH4 GEMV -> pending_res (fused into next layer's residual).
    _dispatch_ih4_gemv(
        down_r8,
        down_ts,
        _immut(mlp_i16),
        _immut(mlp_scales),
        _immut(mlp_sum),
        pending_res,
        m_tokens,
        hidden_dim,
        inter_dim,
        down_bits,
        trellis_depth,
        a0,
        a1,
        inv_scale,
        eff_down_sub,
        pool_ptr,
        0,
        quad2_lut_addr,
        pair3_lut_addr,
        pair4_lut_addr,
    )
    _add_bias_rows(pending_res, down_bias_addr, m_tokens, hidden_dim)


@export("mate_cpu_pool_create")
def mate_cpu_pool_create(num_threads: Int) abi("C") -> Int:
    var addr = external_call["malloc", Int](size_of[CpuThreadPool]())
    if addr == 0:
        return 0
    var ptr = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=addr)
    ptr.unsafe_write(CpuThreadPool(num_threads))
    return addr


@export("mate_cpu_pool_destroy")
def mate_cpu_pool_destroy(pool_ptr: Int) abi("C"):
    if pool_ptr == 0:
        return
    var ptr = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
    ptr.unsafe_deinit_pointee()
    _ = external_call["free", NoneType](pool_ptr)


@export("mate_cpu_arena_create")
def mate_cpu_arena_create(
    m_max: Int,
    hidden: Int,
    qkv_dim: Int,
    inter_dim: Int,
    vocab: Int,
    subspace_dim: Int,
) abi("C") -> Int:
    var addr = external_call["malloc", Int](size_of[CpuDecodeArena]())
    if addr == 0:
        return 0
    var eff_sub = subspace_dim if subspace_dim >= 32 else 64
    var eff_grp = 64 if eff_sub >= 64 else eff_sub
    var pad_hidden = ((hidden + eff_sub - 1) // eff_sub) * eff_sub
    var pad_inter = ((inter_dim + eff_sub - 1) // eff_sub) * eff_sub
    var attn_est = qkv_dim * 4 if qkv_dim < 1024 else qkv_dim
    if attn_est < pad_hidden:
        attn_est = pad_hidden
    var n_heads_est = (attn_est + 63) // 64
    var ptr = Pointer[CpuDecodeArena, MutAnyOrigin](unsafe_from_address=addr)
    ptr.unsafe_write(
        CpuDecodeArena(
            hidden_dim=pad_hidden,
            n_heads=n_heads_est,
            n_kv_heads=1,
            head_dim=64,
            intermediate_dim=pad_inter,
            vocab_size=vocab if vocab > 0 else 64,
            m_max=m_max,
            group_size=eff_grp,
        )
    )
    return addr


@export("mate_cpu_arena_destroy")
def mate_cpu_arena_destroy(arena_ptr: Int) abi("C"):
    if arena_ptr == 0:
        return
    var ptr = Pointer[CpuDecodeArena, MutAnyOrigin](unsafe_from_address=arena_ptr)
    ptr.unsafe_deinit_pointee()
    _ = external_call["free", NoneType](arena_ptr)


@export("mate_repack_cptc_r8_size")
def mate_repack_cptc_r8_size(n_blocks: Int, n_groups: Int, bits: Int) abi("C") -> Int:
    return repack_cptc_r8_size(n_blocks, n_groups, bits)


@export("mate_repack_cptc_r8")
def mate_repack_cptc_r8(
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    r8_out: Pointer[UInt8, MutAnyOrigin],
    n_blocks: Int,
    n_groups: Int,
    bits: Int,
    trellis_depth: Int,
) abi("C"):
    repack_cptc_r8_k_interleaved(packed_w, r8_out, n_blocks, n_groups, bits, trellis_depth)


@export("mate_ih4_cpu_gemv_r8")
def mate_ih4_cpu_gemv_r8(
    packed_r8: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    x_i16: Pointer[Int16, ImmutAnyOrigin],
    x_scales: Pointer[Float32, ImmutAnyOrigin],
    x_sum: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    inv_scale: Float32,
    subspace_dim: Int,
    pool_ptr: Int,
    num_threads: Int,
) abi("C"):
    _dispatch_ih4_gemv(
        packed_r8,
        tile_scales,
        x_i16,
        x_scales,
        x_sum,
        y_out,
        batch_m,
        out_n,
        in_k,
        bits,
        trellis_depth,
        UInt16(a0),
        UInt16(a1),
        inv_scale,
        subspace_dim,
        pool_ptr,
        num_threads,
    )


@export("mate_cpu_fwht_quant_i16_xsum")
def mate_cpu_fwht_quant_i16_xsum(
    x: Pointer[Float32, ImmutAnyOrigin],
    signs_in: Pointer[Int8, ImmutAnyOrigin],
    x_i16_out: Pointer[Int16, MutAnyOrigin],
    x_scales_out: Pointer[Float32, MutAnyOrigin],
    x_sum_out: Pointer[Int32, MutAnyOrigin],
    batch_m: Int,
    in_k: Int,
    subspace_dim: Int,
) abi("C"):
    fwht_quant_i16_xsum(
        x, signs_in, x_i16_out, x_scales_out, x_sum_out, batch_m, in_k, subspace_dim
    )


@export("mate_cpu_fused_res_rmsnorm_fwht_i16_xsum")
def mate_cpu_fused_res_rmsnorm_fwht_i16_xsum(
    hidden: Pointer[Float32, MutAnyOrigin],
    res_in: Pointer[Float32, ImmutAnyOrigin],
    norm_weight: Pointer[Float32, ImmutAnyOrigin],
    signs: Pointer[Int8, ImmutAnyOrigin],
    x_i16_out: Pointer[Int16, MutAnyOrigin],
    x_scales_out: Pointer[Float32, MutAnyOrigin],
    x_sum_out: Pointer[Int32, MutAnyOrigin],
    m_tokens: Int,
    hidden_dim: Int,
    group_size: Int,
    eps: Float32,
    has_residual: Int,
    has_signs: Int,
    weight_offset: Float32,
) abi("C"):
    cpu_fused_residual_rmsnorm_fwht_i16_xsum(
        hidden,
        res_in,
        norm_weight,
        signs,
        x_i16_out,
        x_scales_out,
        x_sum_out,
        m_tokens,
        hidden_dim,
        group_size,
        eps,
        has_residual=(has_residual != 0),
        has_signs=(has_signs != 0),
        weight_offset=weight_offset,
    )


@export("mate_cpu_fused_swiglu_fwht_i16_xsum")
def mate_cpu_fused_swiglu_fwht_i16_xsum(
    gate: Pointer[Float32, ImmutAnyOrigin],
    up: Pointer[Float32, ImmutAnyOrigin],
    signs: Pointer[Int8, ImmutAnyOrigin],
    out_i16: Pointer[Int16, MutAnyOrigin],
    out_scales: Pointer[Float32, MutAnyOrigin],
    out_sum: Pointer[Int32, MutAnyOrigin],
    m_tokens: Int,
    inter_dim: Int,
    group_size: Int,
    row_stride: Int,
    has_signs: Int,
) abi("C"):
    cpu_fused_swiglu_fwht_i16_xsum(
        gate,
        up,
        signs,
        out_i16,
        out_scales,
        out_sum,
        m_tokens,
        inter_dim,
        group_size,
        row_stride=row_stride,
        has_signs=(has_signs != 0),
    )


@export("mate_cpu_fused_qk_norm_rope_r4_pack")
def mate_cpu_fused_qk_norm_rope_r4_pack(
    q_in: Pointer[Float32, ImmutAnyOrigin],
    k_in: Pointer[Float32, ImmutAnyOrigin],
    v_in: Pointer[Float32, ImmutAnyOrigin],
    q_norm_w: Pointer[Float32, ImmutAnyOrigin],
    k_norm_w: Pointer[Float32, ImmutAnyOrigin],
    cos_cache: Pointer[Float32, ImmutAnyOrigin],
    sin_cache: Pointer[Float32, ImmutAnyOrigin],
    q_rot_out: Pointer[Float32, MutAnyOrigin],
    k_packed: Pointer[UInt8, MutAnyOrigin],
    k_scales: Pointer[Float16, MutAnyOrigin],
    v_packed: Pointer[UInt8, MutAnyOrigin],
    v_scales: Pointer[Float16, MutAnyOrigin],
    start_pos: Int,
    m_tokens: Int,
    n_q_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    max_seq_len: Int,
    norm_eps: Float32,
    weight_offset: Float32,
    has_q_norm: Int,
    has_k_norm: Int,
    interleaved_rope: Int,
    rotate_q: Int,
    q_tok_stride: Int,
    k_tok_stride: Int,
    v_tok_stride: Int,
) abi("C"):
    cpu_fused_qk_norm_rope_r4_pack[DType.float16](
        q_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        cos_cache,
        sin_cache,
        q_rot_out,
        k_packed,
        k_scales,
        v_packed,
        v_scales,
        start_pos,
        m_tokens,
        n_q_heads,
        n_kv_heads,
        head_dim,
        rope_dim,
        max_seq_len,
        norm_eps=norm_eps,
        weight_offset=weight_offset,
        has_q_norm=(has_q_norm != 0),
        has_k_norm=(has_k_norm != 0),
        interleaved_rope=(interleaved_rope != 0),
        rotate_q=(rotate_q != 0),
        v_norm_eps=Float32(0.0),
        q_tok_stride=q_tok_stride,
        k_tok_stride=k_tok_stride,
        v_tok_stride=v_tok_stride,
    )


@export("mate_cpu_r4kv_decode_attn_m")
def mate_cpu_r4kv_decode_attn_m(
    q_in: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_scales: Pointer[Float16, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_scales: Pointer[Float16, ImmutAnyOrigin],
    out_f32: Pointer[Float32, MutAnyOrigin],
    out_i16: Pointer[Int16, MutAnyOrigin],
    out_scales: Pointer[Float32, MutAnyOrigin],
    out_sum: Pointer[Int32, MutAnyOrigin],
    o_signs: Pointer[Int8, ImmutAnyOrigin],
    n_q_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    max_seq_len: Int,
    m_tokens: Int,
    attn_scale: Float32,
    q_is_rotated: Int,
    skip_o_fwht: Int,
    quantize_out: Int,
    has_o_signs: Int,
    o_subspace_dim: Int,
    pool_ptr: Int,
    num_threads: Int,
) abi("C"):
    if pool_ptr != 0:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        cpu_r4kv_decode_attn_m_pool[DType.float16](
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
            pool[],
            q_is_rotated=(q_is_rotated != 0),
            skip_o_fwht=(skip_o_fwht != 0),
            quantize_out=(quantize_out != 0),
            has_o_signs=(has_o_signs != 0),
            o_subspace_dim=o_subspace_dim,
            num_threads=num_threads,
        )
    else:
        cpu_r4kv_decode_attn_m[DType.float16](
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
            q_is_rotated=(q_is_rotated != 0),
            skip_o_fwht=(skip_o_fwht != 0),
            quantize_out=(quantize_out != 0),
            has_o_signs=(has_o_signs != 0),
            o_subspace_dim=o_subspace_dim,
            num_threads=num_threads,
        )


@export("mate_cpu_suffix_speculate")
def mate_cpu_suffix_speculate(
    history: Pointer[Int32, ImmutAnyOrigin],
    hist_len: Int,
    draft_out: Pointer[Int32, MutAnyOrigin],
    max_draft: Int,
    min_match_len: Int,
    max_ngram: Int,
) abi("C") -> Int:
    return cpu_suffix_speculate_step(
        history, hist_len, draft_out, max_draft, min_match_len, max_ngram
    )


@export("mate_cpu_rmsnorm_f32")
def mate_cpu_rmsnorm_f32(
    x: Pointer[Float32, ImmutAnyOrigin],
    weight: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    eps: Float32,
    weight_offset: Float32,
) abi("C"):
    cpu_rmsnorm_f32_fast(x, weight, out_y, rows, cols, eps, weight_offset)


@export("mate_cpu_argmax_f32")
def mate_cpu_argmax_f32(
    logits: Pointer[Float32, ImmutAnyOrigin],
    vocab_size: Int,
) abi("C") -> Int:
    return Int(cpu_argmax_f32_simd(logits, vocab_size))


@export("mate_cpu_transformer_layer_m")
def mate_cpu_transformer_layer_m(
    hidden: Pointer[Float32, MutAnyOrigin],
    in_norm_w: Pointer[Float32, ImmutAnyOrigin],
    post_norm_w: Pointer[Float32, ImmutAnyOrigin],
    q_norm_w_addr: Int,
    k_norm_w_addr: Int,
    qkv_r8: Pointer[UInt8, ImmutAnyOrigin],
    qkv_ts: Pointer[Float32, ImmutAnyOrigin],
    qkv_signs: Pointer[Int8, ImmutAnyOrigin],
    qkv_bias_addr: Int,
    o_r8: Pointer[UInt8, ImmutAnyOrigin],
    o_ts: Pointer[Float32, ImmutAnyOrigin],
    o_signs: Pointer[Int8, ImmutAnyOrigin],
    o_bias_addr: Int,
    gu_r8: Pointer[UInt8, ImmutAnyOrigin],
    gu_ts: Pointer[Float32, ImmutAnyOrigin],
    gu_signs: Pointer[Int8, ImmutAnyOrigin],
    gu_bias_addr: Int,
    down_r8: Pointer[UInt8, ImmutAnyOrigin],
    down_ts: Pointer[Float32, ImmutAnyOrigin],
    down_signs: Pointer[Int8, ImmutAnyOrigin],
    down_bias_addr: Int,
    kv_k_packed: Pointer[UInt8, MutAnyOrigin],
    kv_k_scales: Pointer[Float16, MutAnyOrigin],
    kv_v_packed: Pointer[UInt8, MutAnyOrigin],
    kv_v_scales: Pointer[Float16, MutAnyOrigin],
    cos_cache_addr: Int,
    sin_cache_addr: Int,
    m_tokens: Int,
    start_pos: Int,
    max_seq_len: Int,
    hidden_dim: Int,
    q_dim: Int,
    kv_dim: Int,
    inter_dim: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    inv_scale: Float32,
    subspace_dim: Int,
    o_subspace_dim: Int,
    down_subspace_dim: Int,
    rms_eps: Float32,
    rope_theta: Float32,
    rope_interleaved: Int,
    weight_offset: Float32,
    pool_ptr: Int,
    arena_ptr: Int,
) abi("C"):
    if m_tokens <= 0 or arena_ptr == 0:
        return
    var arena = Pointer[CpuDecodeArena, MutAnyOrigin](unsafe_from_address=arena_ptr)
    var pending_res = arena[].x_norm_f32()
    var m_cap = arena[].m_max
    var tok_off = 0
    while tok_off < m_tokens:
        var chunk = m_tokens - tok_off
        if chunk > m_cap:
            chunk = m_cap
        var h_chunk = hidden.unsafe_offset(tok_off * hidden_dim)
        _run_transformer_layer_m(
            h_chunk,
            pending_res,
            in_norm_w,
            post_norm_w,
            q_norm_w_addr,
            k_norm_w_addr,
            qkv_r8,
            qkv_ts,
            qkv_signs,
            qkv_bias_addr,
            o_r8,
            o_ts,
            o_signs,
            o_bias_addr,
            gu_r8,
            gu_ts,
            gu_signs,
            gu_bias_addr,
            down_r8,
            down_ts,
            down_signs,
            down_bias_addr,
            kv_k_packed,
            kv_k_scales,
            kv_v_packed,
            kv_v_scales,
            cos_cache_addr,
            sin_cache_addr,
            chunk,
            start_pos + tok_off,
            max_seq_len,
            hidden_dim,
            q_dim,
            kv_dim,
            inter_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            bits,
            bits,
            bits,
            bits,
            trellis_depth,
            UInt16(a0),
            UInt16(a1),
            inv_scale,
            subspace_dim,
            o_subspace_dim,
            down_subspace_dim,
            rms_eps,
            rope_theta,
            rope_interleaved != 0,
            weight_offset,
            False,
            pool_ptr,
            arena_ptr,
        )
        _add_residual_inplace(h_chunk, _immut(pending_res), chunk, hidden_dim)
        tok_off += chunk


def _forward_layers_m_impl(
    hidden: Pointer[Float32, MutAnyOrigin],
    in_norm_w_ptrs: Pointer[Int, ImmutAnyOrigin],
    post_norm_w_ptrs: Pointer[Int, ImmutAnyOrigin],
    q_norm_w_ptrs_addr: Int,
    k_norm_w_ptrs_addr: Int,
    qkv_r8_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_bias_ptrs_addr: Int,
    o_r8_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_bias_ptrs_addr: Int,
    gu_r8_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_bias_ptrs_addr: Int,
    down_r8_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_bias_ptrs_addr: Int,
    kv_k_packed_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_k_scales_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_v_packed_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_v_scales_ptrs: Pointer[Int, ImmutAnyOrigin],
    layer_bits_addr: Int,
    cos_cache_addr: Int,
    sin_cache_addr: Int,
    num_layers: Int,
    m_tokens: Int,
    start_pos: Int,
    max_seq_len: Int,
    hidden_dim: Int,
    q_dim: Int,
    kv_dim: Int,
    inter_dim: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    inv_scale: Float32,
    subspace_dim: Int,
    o_subspace_dim: Int,
    down_subspace_dim: Int,
    rms_eps: Float32,
    rope_theta: Float32,
    rope_interleaved: Int,
    weight_offset: Float32,
    pool_ptr: Int,
    arena_ptr: Int,
    quad2_lut_addr: Int = 0,
    pair3_lut_addr: Int = 0,
    pair4_lut_addr: Int = 0,
):
    if num_layers <= 0 or m_tokens <= 0 or arena_ptr == 0:
        return
    var arena = Pointer[CpuDecodeArena, MutAnyOrigin](unsafe_from_address=arena_ptr)
    var pending_res = arena[].x_norm_f32()
    var m_cap = arena[].m_max

    var tok_off = 0
    while tok_off < m_tokens:
        var chunk = m_tokens - tok_off
        if chunk > m_cap:
            chunk = m_cap
        var h_chunk = hidden.unsafe_offset(tok_off * hidden_dim)
        var cur_pos = start_pos + tok_off

        for l in range(num_layers):
            var q_nw_addr = (
                Pointer[Int, ImmutAnyOrigin](unsafe_from_address=q_norm_w_ptrs_addr).unsafe_load(l)
                if q_norm_w_ptrs_addr != 0
                else 0
            )
            var k_nw_addr = (
                Pointer[Int, ImmutAnyOrigin](unsafe_from_address=k_norm_w_ptrs_addr).unsafe_load(l)
                if k_norm_w_ptrs_addr != 0
                else 0
            )
            var qkv_b_addr = (
                Pointer[Int, ImmutAnyOrigin](unsafe_from_address=qkv_bias_ptrs_addr).unsafe_load(l)
                if qkv_bias_ptrs_addr != 0
                else 0
            )
            var o_b_addr = (
                Pointer[Int, ImmutAnyOrigin](unsafe_from_address=o_bias_ptrs_addr).unsafe_load(l)
                if o_bias_ptrs_addr != 0
                else 0
            )
            var gu_b_addr = (
                Pointer[Int, ImmutAnyOrigin](unsafe_from_address=gu_bias_ptrs_addr).unsafe_load(l)
                if gu_bias_ptrs_addr != 0
                else 0
            )
            var down_b_addr = (
                Pointer[Int, ImmutAnyOrigin](unsafe_from_address=down_bias_ptrs_addr).unsafe_load(l)
                if down_bias_ptrs_addr != 0
                else 0
            )

            var qkv_b = bits
            var o_b = bits
            var gu_b = bits
            var down_b = bits
            if layer_bits_addr != 0:
                var lb = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=layer_bits_addr)
                qkv_b = Int(lb.unsafe_load(l * 4 + 0))
                o_b = Int(lb.unsafe_load(l * 4 + 1))
                gu_b = Int(lb.unsafe_load(l * 4 + 2))
                down_b = Int(lb.unsafe_load(l * 4 + 3))

            _run_transformer_layer_m(
                h_chunk,
                pending_res,
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=in_norm_w_ptrs.unsafe_load(l)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=post_norm_w_ptrs.unsafe_load(l)),
                q_nw_addr,
                k_nw_addr,
                Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=qkv_r8_ptrs.unsafe_load(l)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=qkv_ts_ptrs.unsafe_load(l)),
                Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=qkv_signs_ptrs.unsafe_load(l)),
                qkv_b_addr,
                Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=o_r8_ptrs.unsafe_load(l)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=o_ts_ptrs.unsafe_load(l)),
                Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=o_signs_ptrs.unsafe_load(l)),
                o_b_addr,
                Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=gu_r8_ptrs.unsafe_load(l)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=gu_ts_ptrs.unsafe_load(l)),
                Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=gu_signs_ptrs.unsafe_load(l)),
                gu_b_addr,
                Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=down_r8_ptrs.unsafe_load(l)),
                Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=down_ts_ptrs.unsafe_load(l)),
                Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=down_signs_ptrs.unsafe_load(l)),
                down_b_addr,
                Pointer[UInt8, MutAnyOrigin](unsafe_from_address=kv_k_packed_ptrs.unsafe_load(l)),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=kv_k_scales_ptrs.unsafe_load(l)),
                Pointer[UInt8, MutAnyOrigin](unsafe_from_address=kv_v_packed_ptrs.unsafe_load(l)),
                Pointer[Float16, MutAnyOrigin](unsafe_from_address=kv_v_scales_ptrs.unsafe_load(l)),
                cos_cache_addr,
                sin_cache_addr,
                chunk,
                cur_pos,
                max_seq_len,
                hidden_dim,
                q_dim,
                kv_dim,
                inter_dim,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_dim,
                qkv_b,
                o_b,
                gu_b,
                down_b,
                trellis_depth,
                UInt16(a0),
                UInt16(a1),
                inv_scale,
                subspace_dim,
                o_subspace_dim,
                down_subspace_dim,
                rms_eps,
                rope_theta,
                rope_interleaved != 0,
                weight_offset,
                l > 0,
                pool_ptr,
                arena_ptr,
                quad2_lut_addr,
                pair3_lut_addr,
                pair4_lut_addr,
            )

        _add_residual_inplace(h_chunk, _immut(pending_res), chunk, hidden_dim)
        tok_off += chunk


@export("mate_cpu_forward_layers_m")
def mate_cpu_forward_layers_m(
    hidden: Pointer[Float32, MutAnyOrigin],
    in_norm_w_ptrs: Pointer[Int, ImmutAnyOrigin],
    post_norm_w_ptrs: Pointer[Int, ImmutAnyOrigin],
    q_norm_w_ptrs_addr: Int,
    k_norm_w_ptrs_addr: Int,
    qkv_r8_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_bias_ptrs_addr: Int,
    o_r8_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_bias_ptrs_addr: Int,
    gu_r8_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_bias_ptrs_addr: Int,
    down_r8_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_bias_ptrs_addr: Int,
    kv_k_packed_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_k_scales_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_v_packed_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_v_scales_ptrs: Pointer[Int, ImmutAnyOrigin],
    layer_bits_addr: Int,
    cos_cache_addr: Int,
    sin_cache_addr: Int,
    num_layers: Int,
    m_tokens: Int,
    start_pos: Int,
    max_seq_len: Int,
    hidden_dim: Int,
    q_dim: Int,
    kv_dim: Int,
    inter_dim: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    inv_scale: Float32,
    subspace_dim: Int,
    o_subspace_dim: Int,
    down_subspace_dim: Int,
    rms_eps: Float32,
    rope_theta: Float32,
    rope_interleaved: Int,
    weight_offset: Float32,
    pool_ptr: Int,
    arena_ptr: Int,
) abi("C"):
    """Run all num_layers Transformer layers (R8 path) in Mojo with zero Python round-trips."""
    _forward_layers_m_impl(
        hidden,
        in_norm_w_ptrs,
        post_norm_w_ptrs,
        q_norm_w_ptrs_addr,
        k_norm_w_ptrs_addr,
        qkv_r8_ptrs,
        qkv_ts_ptrs,
        qkv_signs_ptrs,
        qkv_bias_ptrs_addr,
        o_r8_ptrs,
        o_ts_ptrs,
        o_signs_ptrs,
        o_bias_ptrs_addr,
        gu_r8_ptrs,
        gu_ts_ptrs,
        gu_signs_ptrs,
        gu_bias_ptrs_addr,
        down_r8_ptrs,
        down_ts_ptrs,
        down_signs_ptrs,
        down_bias_ptrs_addr,
        kv_k_packed_ptrs,
        kv_k_scales_ptrs,
        kv_v_packed_ptrs,
        kv_v_scales_ptrs,
        layer_bits_addr,
        cos_cache_addr,
        sin_cache_addr,
        num_layers,
        m_tokens,
        start_pos,
        max_seq_len,
        hidden_dim,
        q_dim,
        kv_dim,
        inter_dim,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dim,
        bits,
        trellis_depth,
        a0,
        a1,
        inv_scale,
        subspace_dim,
        o_subspace_dim,
        down_subspace_dim,
        rms_eps,
        rope_theta,
        rope_interleaved,
        weight_offset,
        pool_ptr,
        arena_ptr,
    )


@export("mate_cpu_forward_layers_u7_m")
def mate_cpu_forward_layers_u7_m(
    hidden: Pointer[Float32, MutAnyOrigin],
    in_norm_w_ptrs: Pointer[Int, ImmutAnyOrigin],
    post_norm_w_ptrs: Pointer[Int, ImmutAnyOrigin],
    q_norm_w_ptrs_addr: Int,
    k_norm_w_ptrs_addr: Int,
    qkv_u7_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    qkv_bias_ptrs_addr: Int,
    o_u7_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    o_bias_ptrs_addr: Int,
    gu_u7_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    gu_bias_ptrs_addr: Int,
    down_u7_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_ts_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_signs_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_bias_ptrs_addr: Int,
    kv_k_packed_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_k_scales_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_v_packed_ptrs: Pointer[Int, ImmutAnyOrigin],
    kv_v_scales_ptrs: Pointer[Int, ImmutAnyOrigin],
    layer_bits_addr: Int,
    cos_cache_addr: Int,
    sin_cache_addr: Int,
    num_layers: Int,
    m_tokens: Int,
    start_pos: Int,
    max_seq_len: Int,
    hidden_dim: Int,
    q_dim: Int,
    kv_dim: Int,
    inter_dim: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    rope_dim: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    inv_scale: Float32,
    subspace_dim: Int,
    o_subspace_dim: Int,
    down_subspace_dim: Int,
    rms_eps: Float32,
    rope_theta: Float32,
    rope_interleaved: Int,
    weight_offset: Float32,
    pool_ptr: Int,
    arena_ptr: Int,
    quad2_lut_addr: Int,
    pair3_lut_addr: Int,
    pair4_lut_addr: Int,
) abi("C"):
    """Run all num_layers Transformer layers using AVX2 u7-LUT GEMV."""
    _forward_layers_m_impl(
        hidden,
        in_norm_w_ptrs,
        post_norm_w_ptrs,
        q_norm_w_ptrs_addr,
        k_norm_w_ptrs_addr,
        qkv_u7_ptrs,
        qkv_ts_ptrs,
        qkv_signs_ptrs,
        qkv_bias_ptrs_addr,
        o_u7_ptrs,
        o_ts_ptrs,
        o_signs_ptrs,
        o_bias_ptrs_addr,
        gu_u7_ptrs,
        gu_ts_ptrs,
        gu_signs_ptrs,
        gu_bias_ptrs_addr,
        down_u7_ptrs,
        down_ts_ptrs,
        down_signs_ptrs,
        down_bias_ptrs_addr,
        kv_k_packed_ptrs,
        kv_k_scales_ptrs,
        kv_v_packed_ptrs,
        kv_v_scales_ptrs,
        layer_bits_addr,
        cos_cache_addr,
        sin_cache_addr,
        num_layers,
        m_tokens,
        start_pos,
        max_seq_len,
        hidden_dim,
        q_dim,
        kv_dim,
        inter_dim,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dim,
        bits,
        trellis_depth,
        a0,
        a1,
        inv_scale,
        subspace_dim,
        o_subspace_dim,
        down_subspace_dim,
        rms_eps,
        rope_theta,
        rope_interleaved,
        weight_offset,
        pool_ptr,
        arena_ptr,
        quad2_lut_addr,
        pair3_lut_addr,
        pair4_lut_addr,
    )


@export("mate_cpu_prefer_u7_lut")
def mate_cpu_prefer_u7_lut() abi("C") -> Int:
    """Return 1 on non-VNNI AVX2 CPUs where u7-LUT beats R8, else 0."""
    comptime if CompilationTarget.has_avx2() and not CompilationTarget.has_vnni():
        return 1
    return 0


@export("mate_repack_cptc_u7_row_size")
def mate_repack_cptc_u7_row_size(n_blocks: Int, n_groups: Int, bits: Int) abi("C") -> Int:
    return repack_cptc_u7_row_size(n_blocks, n_groups, bits)


@export("mate_repack_cptc_u7_rows")
def mate_repack_cptc_u7_rows(
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    u7_out: Pointer[UInt8, MutAnyOrigin],
    n_blocks: Int,
    n_groups: Int,
    bits: Int,
    trellis_depth: Int,
) abi("C"):
    repack_cptc_u7_rows(packed_w, u7_out, n_blocks, n_groups, bits, trellis_depth)


@export("mate_build_ih4_u7_luts")
def mate_build_ih4_u7_luts(
    a0: Int,
    a1: Int,
    quad2_u32_addr: Int,
    pair3_u16_addr: Int,
    pair4_u16_addr: Int,
) abi("C"):
    if quad2_u32_addr != 0:
        build_ih4_quad_u7_lut(
            UInt16(a0),
            UInt16(a1),
            Pointer[UInt32, MutAnyOrigin](unsafe_from_address=quad2_u32_addr),
        )
    if pair3_u16_addr != 0:
        build_ih4_pair_u7_lut(
            3,
            UInt16(a0),
            UInt16(a1),
            Pointer[UInt16, MutAnyOrigin](unsafe_from_address=pair3_u16_addr),
        )
    if pair4_u16_addr != 0:
        build_ih4_pair_u7_lut(
            4,
            UInt16(a0),
            UInt16(a1),
            Pointer[UInt16, MutAnyOrigin](unsafe_from_address=pair4_u16_addr),
        )


@export("mate_ih4_cpu_gemv_u7")
def mate_ih4_cpu_gemv_u7(
    packed_u7: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    x_i16: Pointer[Int16, ImmutAnyOrigin],
    x_scales: Pointer[Float32, ImmutAnyOrigin],
    x_sum: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    quad2_lut_addr: Int,
    pair3_lut_addr: Int,
    pair4_lut_addr: Int,
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    inv_scale: Float32,
    subspace_dim: Int,
    pool_ptr: Int,
    num_threads: Int,
) abi("C"):
    _dispatch_ih4_u7_gemv(
        packed_u7,
        tile_scales,
        x_i16,
        x_scales,
        x_sum,
        y_out,
        quad2_lut_addr,
        pair3_lut_addr,
        pair4_lut_addr,
        batch_m,
        out_n,
        in_k,
        bits,
        trellis_depth,
        UInt16(a0),
        UInt16(a1),
        inv_scale,
        subspace_dim,
        pool_ptr,
        num_threads,
    )


@export("mate_hrq_repacked_nbytes")
def mate_hrq_repacked_nbytes(fmt: Int32, N: Int32, K: Int32) abi("C") -> Int64:
    return hrq_repacked_nbytes(fmt, N, K)


@export("mate_hrq_scales_nbytes")
def mate_hrq_scales_nbytes(fmt: Int32, N: Int32, K: Int32) abi("C") -> Int64:
    return hrq_scales_nbytes(fmt, N, K)


@export("mate_hrq_repack")
def mate_hrq_repack(
    fmt: Int32,
    codes_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_f16_ptr: Pointer[UInt16, ImmutAnyOrigin],
    N: Int32,
    K: Int32,
    out_packed_ptr: Pointer[UInt8, MutAnyOrigin],
    out_scales_f16_ptr: Pointer[UInt16, MutAnyOrigin],
) abi("C") -> Int32:
    return hrq_repack(fmt, codes_ptr, scales_f16_ptr, N, K, out_packed_ptr, out_scales_f16_ptr)


@export("mate_hrq_gemv_pool")
def mate_hrq_gemv_pool(
    fmt: Int32,
    packed_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_f16_ptr: Pointer[UInt16, ImmutAnyOrigin],
    signs_in_ptr: Int,
    x_f32_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_f32_ptr: Pointer[Float32, MutAnyOrigin],
    N: Int32,
    K: Int32,
    M: Int32,
    apply_fwht: Int32,
    n_threads: Int32,
) abi("C") -> Int32:
    return hrq_gemv_pool_impl(
        fmt,
        packed_ptr,
        scales_f16_ptr,
        signs_in_ptr,
        x_f32_ptr,
        y_f32_ptr,
        N,
        K,
        M,
        apply_fwht,
        n_threads,
    )


@export("mate_hrq_dequant_f32")
def mate_hrq_dequant_f32(
    fmt: Int32,
    codes_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_f16_ptr: Pointer[UInt16, ImmutAnyOrigin],
    signs_in_ptr: Int,
    out_f32_ptr: Pointer[Float32, MutAnyOrigin],
    N: Int32,
    K: Int32,
    apply_inv_fwht: Int32,
) abi("C") -> Int32:
    return hrq_dequant_f32(
        fmt, codes_ptr, scales_f16_ptr, signs_in_ptr, out_f32_ptr, N, K, apply_inv_fwht
    )


@export("mate_cpu_forward_layers_hrq_m")
def mate_cpu_forward_layers_hrq_m(
    x_in_out: Pointer[Float32, MutAnyOrigin],
    M: Int32,
    n_layers: Int32,
    H: Int32,
    H_q: Int32,
    H_kv: Int32,
    D: Int32,
    I: Int32,
    pos_start: Int32,
    max_seq: Int32,
    rms_eps: Float32,
    has_qk_norm: Int32,
    kv_bits: Int32,
    qkv_fmt: Int32,
    o_fmt: Int32,
    gu_fmt: Int32,
    down_fmt: Int32,
    in_norm_w_ptrs: Int,
    post_norm_w_ptrs: Int,
    q_norm_w_ptrs: Int,
    k_norm_w_ptrs: Int,
    qkv_packed_ptrs: Int,
    qkv_scales_ptrs: Int,
    qkv_signs_ptrs: Int,
    o_packed_ptrs: Int,
    o_scales_ptrs: Int,
    o_signs_ptrs: Int,
    gu_packed_ptrs: Int,
    gu_scales_ptrs: Int,
    gu_signs_ptrs: Int,
    down_packed_ptrs: Int,
    down_scales_ptrs: Int,
    down_signs_ptrs: Int,
    k_packed_ptrs: Int,
    k_scales_ptrs: Int,
    v_packed_ptrs: Int,
    v_scales_ptrs: Int,
    cos_ptr: Int,
    sin_ptr: Int,
    final_norm_w_ptr: Int,
    lm_fmt: Int32,
    lm_vocab: Int32,
    lm_packed_ptr: Int,
    lm_scales_ptr: Int,
    lm_signs_ptr: Int,
    logits_out_ptr: Int,
    last_only: Int32,
    n_threads: Int32,
) abi("C") -> Int32:
    return cpu_forward_layers_hrq_m_impl(
        x_in_out,
        M,
        n_layers,
        H,
        H_q,
        H_kv,
        D,
        I,
        pos_start,
        max_seq,
        rms_eps,
        has_qk_norm,
        kv_bits,
        qkv_fmt,
        o_fmt,
        gu_fmt,
        down_fmt,
        in_norm_w_ptrs,
        post_norm_w_ptrs,
        q_norm_w_ptrs,
        k_norm_w_ptrs,
        qkv_packed_ptrs,
        qkv_scales_ptrs,
        qkv_signs_ptrs,
        o_packed_ptrs,
        o_scales_ptrs,
        o_signs_ptrs,
        gu_packed_ptrs,
        gu_scales_ptrs,
        gu_signs_ptrs,
        down_packed_ptrs,
        down_scales_ptrs,
        down_signs_ptrs,
        k_packed_ptrs,
        k_scales_ptrs,
        v_packed_ptrs,
        v_scales_ptrs,
        cos_ptr,
        sin_ptr,
        final_norm_w_ptr,
        lm_fmt,
        lm_vocab,
        lm_packed_ptr,
        lm_scales_ptr,
        lm_signs_ptr,
        logits_out_ptr,
        last_only,
        n_threads,
    )


@export("mate_hrq_moe_cold_experts_pool")
def mate_hrq_moe_cold_experts_pool(
    pool_ptr: Int,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    cold_tok_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_expert_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_weights: Pointer[Float32, ImmutAnyOrigin],
    n_cold_jobs: Int32,
    gate_up_ptrs: Pointer[Int, ImmutAnyOrigin],
    gate_up_sc: Pointer[Int, ImmutAnyOrigin],
    down_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_sc: Pointer[Int, ImmutAnyOrigin],
    signs_in: Int,
    down_signs: Int,
    hrq_fmt: Int32,
    hidden_size: Int32,
    inter_size: Int32,
    act_kind: Int32,
    out_f32: Pointer[Float32, MutAnyOrigin],
) abi("C") -> Int32:
    return hrq_moe_cold_experts_pool_impl(
        pool_ptr,
        x_f32,
        cold_tok_ids,
        cold_expert_ids,
        cold_weights,
        n_cold_jobs,
        gate_up_ptrs,
        gate_up_sc,
        down_ptrs,
        down_sc,
        signs_in,
        down_signs,
        hrq_fmt,
        hidden_size,
        inter_size,
        act_kind,
        out_f32,
    )


@export("mate_async_spin_pool_create")
def mate_async_spin_pool_create(num_workers: Int32, ring_cap: Int32) abi("C") -> Int:
    var rc_eff = Int(ring_cap) if Int(ring_cap) > 0 else ASYNC_RING_CAP
    var nw_eff = Int(num_workers) if Int(num_workers) > 0 else 1
    return async_spin_pool_create(nw_eff, rc_eff)


@export("mate_async_spin_pool_destroy")
def mate_async_spin_pool_destroy(pool_addr: Int) abi("C"):
    async_spin_pool_destroy(pool_addr)


@export("mate_hrq_moe_submit_async")
def mate_hrq_moe_submit_async(
    pool_ptr: Int,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    cold_tok_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_expert_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_weights: Pointer[Float32, ImmutAnyOrigin],
    n_cold_jobs: Int32,
    gate_up_ptrs: Pointer[Int, ImmutAnyOrigin],
    gate_up_sc: Pointer[Int, ImmutAnyOrigin],
    down_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_sc: Pointer[Int, ImmutAnyOrigin],
    signs_in: Int,
    down_signs: Int,
    hrq_fmt: Int32,
    hidden_size: Int32,
    inter_size: Int32,
    act_kind: Int32,
    out_f32: Pointer[Float32, MutAnyOrigin],
) abi("C") -> Int64:
    return hrq_moe_submit_async(
        pool_ptr,
        x_f32,
        cold_tok_ids,
        cold_expert_ids,
        cold_weights,
        n_cold_jobs,
        gate_up_ptrs,
        gate_up_sc,
        down_ptrs,
        down_sc,
        signs_in,
        down_signs,
        hrq_fmt,
        hidden_size,
        inter_size,
        act_kind,
        out_f32,
    )


@export("mate_hrq_moe_wait")
def mate_hrq_moe_wait(job_id: Int64) abi("C") -> Int32:
    return hrq_moe_wait(job_id)


@export("mate_hrq_moe_poll")
def mate_hrq_moe_poll(job_id: Int64) abi("C") -> Int32:
    return hrq_moe_poll(job_id)


@export("mate_cpu_suffix_propose")
def mate_cpu_suffix_propose(
    history_ptr: Pointer[Int32, ImmutAnyOrigin],
    history_len: Int32,
    max_draft: Int32,
    out_draft_ptr: Pointer[Int32, MutAnyOrigin],
    out_len_ptr: Pointer[Int32, MutAnyOrigin],
) abi("C") -> Int32:
    return cpu_suffix_propose(history_ptr, history_len, max_draft, out_draft_ptr, out_len_ptr)


@export("mate_cpu_fsm_mask_logits")
def mate_cpu_fsm_mask_logits(
    logits_ptr: Pointer[Float32, MutAnyOrigin],
    vocab_size: Int32,
    allowed_bitset_ptr: Pointer[UInt8, ImmutAnyOrigin],
) abi("C") -> Int32:
    return cpu_fsm_mask_logits(logits_ptr, vocab_size, allowed_bitset_ptr)


@export("mate_engram_hash_ngrams")
def mate_engram_hash_ngrams(
    tokens: Pointer[Int64, ImmutAnyOrigin],
    out_indices: Pointer[Int64, MutAnyOrigin],
    seq_len: Int64,
    query_start: Int64,
    min_order: Int32,
    max_order: Int32,
    num_heads: Int32,
    table_size: Int64,
    seed: UInt64,
    pad_token: Int64,
) abi("C") -> Int32:
    return engram_hash_ngrams(
        tokens,
        out_indices,
        seq_len,
        query_start,
        min_order,
        max_order,
        num_heads,
        table_size,
        seed,
        pad_token,
    )


@export("mate_engram_encode_ngq2_rows")
def mate_engram_encode_ngq2_rows(
    weights: Pointer[Float32, ImmutAnyOrigin],
    lut: Pointer[Float32, ImmutAnyOrigin],
    rows_out: Pointer[UInt8, MutAnyOrigin],
    num_rows: Int64,
    row_dim: Int32,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    beam_width: Int32,
) abi("C") -> Int32:
    return engram_encode_ngq2_rows(
        weights,
        lut,
        rows_out,
        num_rows,
        row_dim,
        tile_len,
        trellis_depth,
        a0,
        a1,
        beam_width,
    )


@export("mate_engram_gather_decode_f32")
def mate_engram_gather_decode_f32(
    fmt: Int32,
    table_ptr: Int,
    fd: Int32,
    data_offset: Int64,
    row_indices: Pointer[Int64, ImmutAnyOrigin],
    num_gather: Int32,
    num_table_rows: Int64,
    row_dim: Int32,
    row_stride: Int64,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    lut: Pointer[Float32, ImmutAnyOrigin],
    out_f32: Pointer[Float32, MutAnyOrigin],
) abi("C") -> Int32:
    return engram_gather_decode_f32(
        fmt,
        table_ptr,
        fd,
        data_offset,
        row_indices,
        num_gather,
        num_table_rows,
        row_dim,
        row_stride,
        tile_len,
        trellis_depth,
        a0,
        a1,
        lut,
        out_f32,
    )


@export("mate_engram_gather_decode_bf16")
def mate_engram_gather_decode_bf16(
    fmt: Int32,
    table_ptr: Int,
    fd: Int32,
    data_offset: Int64,
    row_indices: Pointer[Int64, ImmutAnyOrigin],
    num_gather: Int32,
    num_table_rows: Int64,
    row_dim: Int32,
    row_stride: Int64,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    lut: Pointer[Float32, ImmutAnyOrigin],
    out_bf16: Pointer[UInt16, MutAnyOrigin],
) abi("C") -> Int32:
    return engram_gather_decode_bf16(
        fmt,
        table_ptr,
        fd,
        data_offset,
        row_indices,
        num_gather,
        num_table_rows,
        row_dim,
        row_stride,
        tile_len,
        trellis_depth,
        a0,
        a1,
        lut,
        out_bf16,
    )


@export("mate_cpu_inkling_dyn_conv4")
def mate_cpu_inkling_dyn_conv4(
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
) abi("C") -> Int32:
    return cpu_inkling_dyn_conv4_impl(
        x_in,
        ring_buf,
        taps,
        ring_pos,
        residual_addr,
        bias_addr,
        out_f32,
        m_tokens_i32,
        n_heads_i32,
        head_dim_i32,
        tap_mode_i32,
        update_ring_i32,
        advance_ring_pos_i32,
    )


@export("mate_cpu_inkling_attn_m")
def mate_cpu_inkling_attn_m(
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
) abi("C") -> Int32:
    return cpu_inkling_attn_m_impl(
        q_in,
        k_cache_addr,
        k_scales_addr,
        v_cache_addr,
        v_scales_addr,
        q_rel_addr,
        rel_table_addr,
        sink_logit_addr,
        attn_gate_addr,
        out_f32,
        m_tokens_i32,
        h_q_i32,
        h_kv_i32,
        head_dim_i32,
        d_rel_i32,
        pos_start_i32,
        max_seq_i32,
        sliding_window_i32,
        rel_extent_i32,
        rel_heads_i32,
        kv_mode_i32,
        attn_scale,
        rel_scale,
        qk_l2_clip,
        rel_l2_clip,
        v_norm_eps,
        log_scale_n_floor_i32,
        log_scale_alpha,
        n_threads_i32,
    )


@export("mate_cpu_inkling_loop_ctrl")
def mate_cpu_inkling_loop_ctrl(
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
) abi("C") -> Int32:
    return cpu_inkling_loop_ctrl_impl(
        x_in_addr,
        depth_hist_addr,
        q_proj_addr,
        key_norm_w_addr,
        m_in_addr,
        w_f_down_addr,
        w_f_up_addr,
        w_g_down_addr,
        w_g_up_addr,
        b_f_down_addr,
        b_f_up_addr,
        b_g_down_addr,
        b_g_up_addr,
        out_norm_w_addr,
        x_eff_out_addr,
        y_ctrl_out_addr,
        y_norm_out_addr,
        m_tokens_i32,
        k_hist_i32,
        n_ctrl_i32,
        rank_r_i32,
        hidden_dim_i32,
        concat_xm_i32,
        attn_scale,
        rms_eps,
    )


@export("mate_cpu_gdn_step_m")
def mate_cpu_gdn_step_m(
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
) abi("C") -> Int32:
    return cpu_gdn_step_m_impl(
        qkv_in,
        z_in,
        a_in,
        b_in,
        a_log,
        dt_bias,
        norm_w,
        state_addr,
        conv_state_addr,
        conv_w_addr,
        conv_b_addr,
        out_f32,
        m_tokens_i32,
        num_k_heads_i32,
        num_v_heads_i32,
        head_k_dim_i32,
        head_v_dim_i32,
        conv_kernel_i32,
        conv_apply_silu_i32,
        state_is_bf16_i32,
        update_state_i32,
        norm_eps,
        n_threads_i32,
    )


@export("mate_cpu_moe_route_and_ffn_m")
def mate_cpu_moe_route_and_ffn_m(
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
) abi("C") -> Int32:
    return cpu_moe_route_and_ffn_m_impl(
        x_in,
        router_logits_addr,
        router_w_addr,
        router_bias_addr,
        gate_up_ptrs_addr,
        gate_up_sc_addr,
        down_ptrs_addr,
        down_sc_addr,
        signs_in_addr,
        down_signs_addr,
        shared_gu_ptr_addr,
        shared_gu_sc_addr,
        shared_down_ptr_addr,
        shared_down_sc_addr,
        shared_signs_in_addr,
        shared_down_signs_addr,
        shared_gate_w_addr,
        out_f32,
        topk_ids_out_addr,
        topk_w_out_addr,
        m_tokens_i32,
        hidden_size_i32,
        inter_size_i32,
        shared_inter_size_i32,
        n_experts_i32,
        top_k_i32,
        routing_mode_i32,
        renorm_i32,
        route_scale,
        hrq_fmt_i32,
        act_kind_i32,
        gate_cap,
        up_cap,
        n_threads_i32,
    )


@export("mate_cpu_forward_frontier_layers_m")
def mate_cpu_forward_frontier_layers_m(
    x_in_out: Pointer[Float32, MutAnyOrigin],
    token_ids_addr: Int,
    layer_descs: Pointer[Int64, ImmutAnyOrigin],
    layer_f32_params: Pointer[Float32, ImmutAnyOrigin],
    global_cfg: Pointer[Int64, ImmutAnyOrigin],
    global_f32: Pointer[Float32, ImmutAnyOrigin],
    logits_out_addr: Int,
) abi("C") -> Int32:
    return cpu_forward_frontier_layers_m_impl(
        x_in_out,
        token_ids_addr,
        layer_descs,
        layer_f32_params,
        global_cfg,
        global_f32,
        logits_out_addr,
    )


@export("mate_cpu_norm_head_argmax_f32")
def mate_cpu_norm_head_argmax_f32(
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
) abi("C") -> Int32:
    return cpu_norm_head_argmax_f32_impl(
        hidden,
        norm_w_addr,
        lm_head_w,
        lm_head_bias_addr,
        logits_out_addr,
        argmax_out_addr,
        m_tokens_i32,
        hidden_dim_i32,
        vocab_size_i32,
        rms_eps,
        weight_offset,
        softcap,
        n_threads_i32,
    )


@export("mate_cpu_decode_step_fused")
def mate_cpu_decode_step_fused(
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
) abi("C") -> Int32:
    return cpu_decode_step_fused_impl(
        embed_weight,
        embed_vocab_i32,
        start_token_id,
        pos_start_i32,
        n_steps_i32,
        eos_token_ids_addr,
        n_eos_i32,
        layer_descs,
        layer_f32_params,
        global_cfg,
        global_f32,
        out_token_ids,
        out_n_emitted,
        out_last_logits_addr,
    )


@export("mate_cptc_tqir_decode_tile_i8_simd")
def mate_cptc_tqir_decode_tile_i8_simd(
    packed: Pointer[UInt8, ImmutAnyOrigin],
    lut_i8: Pointer[Int8, ImmutAnyOrigin],
    out_buf: Pointer[Int8, MutAnyOrigin],
    num_tiles: Int,
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
) abi("C"):
    var bytes_per_tile = (tile_len * bits + 7) >> 3
    for t in range(num_tiles):
        cptc_tqir_decode_tile_i8_simd(
            packed.unsafe_offset(t * bytes_per_tile),
            lut_i8,
            out_buf.unsafe_offset(t * tile_len),
            tile_len,
            bits,
            trellis_depth,
            UInt16(a0),
            UInt16(a1),
        )


@export("mate_cptc_tqir_gemv_simd")
def mate_cptc_tqir_gemv_simd(
    x_i8: Pointer[Int8, ImmutAnyOrigin],
    x_scales: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_i8: Pointer[Int8, ImmutAnyOrigin],
    lut_i8_scale: Float32,
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: Int,
    a1: Int,
    subspace_dim: Int,
) abi("C"):
    cptc_tqir_gemv_simd(
        x_i8,
        x_scales,
        packed_w,
        tile_scales,
        lut_i8,
        lut_i8_scale,
        y_out,
        batch_m,
        out_n,
        in_k,
        bits,
        trellis_depth,
        UInt16(a0),
        UInt16(a1),
        subspace_dim,
    )


