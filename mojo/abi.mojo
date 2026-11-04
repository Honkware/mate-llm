"""C-ABI shared library exports for loom (pure Apache-2.0 Mojo 1.2 core)."""
from std.memory import Pointer
from hadamard import fwht_rows_inplace, signed_fwht_rows
from cptc import cptc_decode_tile_f32, cptc_decode_tile_i8, cptc_encode_tiles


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


