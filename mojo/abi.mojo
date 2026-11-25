"""C-ABI shared library exports for loom (pure Apache-2.0 Mojo 1.2 core)."""
from std.memory import Pointer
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


@export("loom_fwht_rows")
def loom_fwht_rows(
    data: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    block_size: Int,
) abi("C"):
    fwht_rows_inplace(data, rows, cols, block_size)


@export("loom_signed_fwht_rows")
def loom_signed_fwht_rows(
    src: Pointer[Float32, ImmutAnyOrigin],
    signs: Pointer[Int8, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    block_size: Int,
    inverse: Int,
) abi("C"):
    signed_fwht_rows(src, signs, dst, rows, cols, block_size, inverse != 0)


@export("loom_cptc_encode_tiles")
def loom_cptc_encode_tiles(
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


@export("loom_cptc_decode_tiles_f32")
def loom_cptc_decode_tiles_f32(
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


@export("loom_cptc_decode_tiles_i8")
def loom_cptc_decode_tiles_i8(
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


@export("loom_trellis_linear_fwd_f32")
def loom_trellis_linear_fwd_f32(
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
    trellis_linear_forward_f32(
        x, packed_w, tile_scales, lut_f32, signs_in, y_out,
        batch_m, out_n, in_k, bits, trellis_depth, UInt16(a0), UInt16(a1), subspace_dim,
    )


@export("loom_trellis_linear_fwd_i8")
def loom_trellis_linear_fwd_i8(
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


@export("loom_trellis_linear_bwd_dx")
def loom_trellis_linear_bwd_dx(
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


@export("loom_rmsnorm_fwd")
def loom_rmsnorm_fwd(
    x: Pointer[Float32, ImmutAnyOrigin],
    weight: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    rstd_out: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    eps: Float32,
) abi("C"):
    rmsnorm_forward(x, weight, out_y, rstd_out, rows, cols, eps)


@export("loom_rmsnorm_bwd")
def loom_rmsnorm_bwd(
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


@export("loom_rope_apply")
def loom_rope_apply(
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


@export("loom_swiglu_fwd")
def loom_swiglu_fwd(
    gate: Pointer[Float32, ImmutAnyOrigin],
    up: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    swiglu_forward(gate, up, out_y, n)


@export("loom_swiglu_bwd")
def loom_swiglu_bwd(
    dy: Pointer[Float32, ImmutAnyOrigin],
    gate: Pointer[Float32, ImmutAnyOrigin],
    up: Pointer[Float32, ImmutAnyOrigin],
    dgate_out: Pointer[Float32, MutAnyOrigin],
    dup_out: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    swiglu_backward(dy, gate, up, dgate_out, dup_out, n)


@export("loom_chunked_ce_fwd_bwd")
def loom_chunked_ce_fwd_bwd(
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


@export("loom_isoquant_rotate")
def loom_isoquant_rotate(
    buf: Pointer[Float32, MutAnyOrigin],
    quats: Pointer[Float32, ImmutAnyOrigin],
    dim: Int,
    inverse: Int,
) abi("C"):
    isoquant_rotate_inplace(buf, quats, dim, inverse != 0)


@export("loom_isoquant_pack_3bit")
def loom_isoquant_pack_3bit(
    src: Pointer[Float32, ImmutAnyOrigin],
    quats: Pointer[Float32, ImmutAnyOrigin],
    codebook: Pointer[Float32, ImmutAnyOrigin],
    packed_out: Pointer[UInt8, MutAnyOrigin],
    scales_out: Pointer[Float32, MutAnyOrigin],
    n_vecs: Int,
    dim: Int,
) abi("C"):
    isoquant_pack_3bit(src, quats, codebook, packed_out, scales_out, n_vecs, dim)


@export("loom_isoquant_decode_attn")
def loom_isoquant_decode_attn(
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
