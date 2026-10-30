"""C-ABI shared library exports for loom (pure Apache-2.0 Mojo 1.2 core)."""
from std.memory import Pointer
from hadamard import fwht_rows_inplace, signed_fwht_rows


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


