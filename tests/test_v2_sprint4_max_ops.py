"""MATE v2 Sprint 4 Milestone M1 (U24 + U33) Mojo 1.2 / MAX 26.7 GPU Ops tests."""
from __future__ import annotations

import ctypes
import mmap
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import mate._bridge as bridge
from mate.cuda_ext._ops_gdn import gdn_decode_step_ref
from mate.e8_kv import E8_RATE_CONFIGS, E8LatticeKVCache
from mate.linear import (
    TrellisLinear,
    _build_state_vals_1024,
    _fwht_torch_subspace,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_OPS_DIR = REPO_ROOT / "max_ops"

OWNED_FILES = [
    REPO_ROOT / "max_ops" / "gemv_m1_ops.mojo",
    REPO_ROOT / "max_ops" / "e8_ops.mojo",
    REPO_ROOT / "max_ops" / "mate_ops.mojo",
    REPO_ROOT / "max_ops" / "gdn_ops.mojo",
    REPO_ROOT / "mate" / "_bridge.py",
    REPO_ROOT / "tests" / "test_gemv_m1_ops.py",
    REPO_ROOT / "tests" / "test_e8_mojo_ops.py",
    REPO_ROOT / "tests" / "test_v2_sprint4_max_ops.py",
]


def _find_mojo_bin() -> str:
    venv_mojo = Path(sys.executable).parent / "mojo"
    if venv_mojo.is_file():
        return str(venv_mojo)
    found = shutil.which("mojo")
    if found:
        return found
    raise RuntimeError("mojo compiler not found")


def _write_max267_stubs(stub_root: Path) -> None:
    """Create minimal MAX 26.7 stub modules so Mojo 1.2 compiles all max_ops/*.mojo."""
    (stub_root / "max" / "gpu" / "host").mkdir(parents=True, exist_ok=True)
    (stub_root / "max" / "gpu" / "memory").mkdir(parents=True, exist_ok=True)
    (stub_root / "max" / "gpu" / "primitives" / "warp").mkdir(parents=True, exist_ok=True)
    (stub_root / "max" / "gpu" / "primitives" / "grid_controls").mkdir(parents=True, exist_ok=True)
    (stub_root / "max" / "gpu" / "intrinsics").mkdir(parents=True, exist_ok=True)
    (stub_root / "extensibility").mkdir(parents=True, exist_ok=True)

    (stub_root / "max" / "__init__.mojo").write_text("", encoding="ascii")
    (stub_root / "max" / "gpu" / "primitives" / "__init__.mojo").write_text("", encoding="ascii")
    (stub_root / "max" / "gpu" / "memory" / "__init__.mojo").write_text(
        "from std.memory import AddressSpace\n",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "primitives" / "warp" / "__init__.mojo").write_text(
        """
def shuffle_down(val: SIMD, offset: UInt32) -> type_of(val):
    return val


def shuffle_idx(val: SIMD, offset: UInt32) -> type_of(val):
    return val


def shuffle_xor(val: SIMD, offset: UInt32) -> type_of(val):
    return val
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "primitives" / "grid_controls" / "__init__.mojo").write_text(
        """
@fieldwise_init
struct PDLLevel(Copyable, Movable, TrivialRegisterPassable):
    var _val: Int32
    comptime OVERLAP_AT_BEGINNING = PDLLevel(1)
    comptime OVERLAP_AT_END = PDLLevel(2)


def wait_on_dependent_grids():
    pass


def launch_dependent_grids():
    pass


def pdl_launch_attributes(level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING) -> Int32:
    return level._val


struct PDL:
    def __init__(out self):
        pass

    def __enter__(self):
        wait_on_dependent_grids()

    def __exit__(self):
        launch_dependent_grids()
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "intrinsics" / "__init__.mojo").write_text(
        """
def byte_permute(a: UInt32, b: UInt32, c: UInt32) -> UInt32:
    var combined = UInt64(a) | (UInt64(b) << UInt64(32))
    var out = UInt32(0)
    comptime for i in range(4):
        var sel = (c >> UInt32(i * 4)) & UInt32(0x7)
        var byte_val = UInt32((combined >> UInt64(sel * UInt32(8))) & UInt64(0xFF))
        out |= byte_val << UInt32(i * 8)
    return out


def lop[lut: Int32](a: UInt32, b: UInt32, c: UInt32) -> UInt32:
    var out = UInt32(0)
    comptime if (lut & 0x01) != 0:
        out |= (~a) & (~b) & (~c)
    comptime if (lut & 0x02) != 0:
        out |= (~a) & (~b) & c
    comptime if (lut & 0x04) != 0:
        out |= (~a) & b & (~c)
    comptime if (lut & 0x08) != 0:
        out |= (~a) & b & c
    comptime if (lut & 0x10) != 0:
        out |= a & (~b) & (~c)
    comptime if (lut & 0x20) != 0:
        out |= a & (~b) & c
    comptime if (lut & 0x40) != 0:
        out |= a & b & (~c)
    comptime if (lut & 0x80) != 0:
        out |= a & b & c
    return out
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "__init__.mojo").write_text(
        """
struct _Dim3:
    var x: UInt
    var y: UInt
    var z: UInt

    def __init__(out self):
        self.x = 0
        self.y = 0
        self.z = 0


comptime block_idx = _Dim3()
comptime block_dim = _Dim3()
comptime thread_idx = _Dim3()


def barrier():
    pass
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "host" / "info.mojo").write_text(
        """
def is_cpu[target: StaticString]() -> Bool:
    return target == "cpu"


def is_gpu[target: StaticString]() -> Bool:
    return target != "cpu"
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "host" / "__init__.mojo").write_text(
        """
struct DeviceContext:
    def __init__(out self):
        pass

    def enqueue_function[
        T: AnyType, //, func: T, *Ts: AnyType, G: AnyType, B: AnyType
    ](self, *args: *Ts, grid_dim: G, block_dim: B) raises:
        pass
""",
        encoding="ascii",
    )
    (stub_root / "extensibility" / "__init__.mojo").write_text(
        """
from std.memory import Pointer


trait Input:
    pass


trait Output:
    pass


trait Tensor:
    pass


struct _TileTensor(Copyable, Movable):
    var ptr: Pointer[UInt8, MutUntrackedOrigin]

    def __init__(out self, ptr: Pointer[UInt8, MutUntrackedOrigin]):
        self.ptr = ptr

    def __copyinit__(out self, copy: Self):
        self.ptr = copy.ptr

    def __moveinit__(out self, deinit take: Self):
        self.ptr = take.ptr

    def dim[i: Int](self) -> Int:
        return 0


trait TileTensorable:
    def to_tile_tensor(self) -> _TileTensor: ...
""",
        encoding="ascii",
    )


def _strip_register_decorators(src: str) -> str:
    return "\n".join(
        line for line in src.splitlines() if not line.strip().startswith("@extensibility.register(")
    )


def _compile_mojo_with_harness(
    tmp_dir: Path,
    mojo_src_path: Path,
    extra_harness: str,
    lib_name: str,
) -> ctypes.CDLL:
    stub_root = tmp_dir / f"stubs_{lib_name}"
    _write_max267_stubs(stub_root)
    cleaned = _strip_register_decorators(mojo_src_path.read_text(encoding="ascii"))
    harness_src = cleaned + "\n\n" + extra_harness + "\n"
    harness_path = tmp_dir / f"{lib_name}_harness.mojo"
    harness_path.write_text(harness_src, encoding="ascii")
    out_so = tmp_dir / f"lib{lib_name}.so"
    cmd = [
        _find_mojo_bin(),
        "build",
        "--emit",
        "shared-lib",
        "-O2",
        "-I",
        str(stub_root),
        str(harness_path),
        "-o",
        str(out_so),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Mojo compilation failed for {mojo_src_path.name}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return ctypes.CDLL(str(out_so))


@pytest.fixture(scope="module")
def sprint4_gemv_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    tmp_dir = tmp_path_factory.mktemp("s4_gemv")
    harness = """
struct _StubTensor(Input, Output, Tensor, TileTensorable):
    var raw: Pointer[UInt8, MutUntrackedOrigin]
    def __init__(out self, raw: Pointer[UInt8, MutUntrackedOrigin]):
        self.raw = raw
    def to_tile_tensor(self) -> extensibility._TileTensor:
        return extensibility._TileTensor(self.raw)


@export("s4_gemv_typecheck_all")
def s4_gemv_typecheck_all(
    y: Pointer[Float32, MutAnyOrigin],
    x: Pointer[Float32, ImmutAnyOrigin],
    w: Pointer[UInt8, ImmutAnyOrigin],
    ts: Pointer[Float32, ImmutAnyOrigin],
    sv: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
) abi("C"):
    trellis_gemv_m1_gpu_kernel(x, w, ts, sv, cfg, y, Int64(0), Int64(0), Int64(0), Int64(64))
    trellis_gemv_m1_swiglu_gpu_kernel(x, w, ts, sv, cfg, y, Int64(0), Int64(0), Int64(0), Int64(64))
    var raw = y.unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[UInt8]()
    var t = _StubTensor(raw)
    var ctx = DeviceContext()
    try:
        MateTrellisGemvM1Op.execute["cpu"](t, t, t, t, t, t, ctx)
        MateTrellisGemvM1Op.execute["gpu"](t, t, t, t, t, t, ctx)
        MateTrellisGemvM1SwiGLUOp.execute["cpu"](t, t, t, t, t, t, ctx)
        MateTrellisGemvM1SwiGLUOp.execute["gpu"](t, t, t, t, t, t, ctx)
    except:
        pass
"""
    lib = _compile_mojo_with_harness(tmp_dir, MAX_OPS_DIR / "gemv_m1_ops.mojo", harness, "s4_gemv")
    vp = ctypes.c_void_p
    c_ssize = ctypes.c_ssize_t
    lib.mate_trellis_gemv_m1_swiglu_cpu.argtypes = [vp, vp, vp, vp, vp, vp, c_ssize]
    lib.mate_trellis_gemv_m1_swiglu_cpu.restype = None
    lib.mate_gemv_splitk_partition_cpu.argtypes = [vp, vp, c_ssize, c_ssize]
    lib.mate_gemv_splitk_partition_cpu.restype = None
    return lib


@pytest.fixture(scope="module")
def sprint4_e8_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    tmp_dir = tmp_path_factory.mktemp("s4_e8")
    harness = """
struct _StubTensor(Input, Output, Tensor, TileTensorable):
    var raw: Pointer[UInt8, MutUntrackedOrigin]
    def __init__(out self, raw: Pointer[UInt8, MutUntrackedOrigin]):
        self.raw = raw
    def to_tile_tensor(self) -> extensibility._TileTensor:
        return extensibility._TileTensor(self.raw)


@export("s4_e8_decode_single_cpu")
def s4_e8_decode_single_cpu(
    out_rot: Pointer[Float32, MutAnyOrigin],
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    attn_scale: Pointer[Float32, ImmutAnyOrigin],
    batch_sz: Int,
    n_q_heads: Int,
    n_kv_heads: Int,
    max_seq_len: Int,
    bytes_per_vec_k: Int,
    bytes_per_vec_v: Int,
    dim: Int,
    cfg_len: Int,
    betas_len: Int,
) abi("C"):
    _e8_decode_attn_cpu(
        q_rot, k_packed, k_rms, v_packed, v_rms, betas, cfg, attn_scale, out_rot,
        batch_sz, n_q_heads, n_kv_heads, max_seq_len,
        bytes_per_vec_k, bytes_per_vec_v, dim, cfg_len, betas_len,
    )


@export("s4_e8_typecheck_all")
def s4_e8_typecheck_all(
    out_rot: Pointer[Float32, MutAnyOrigin],
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    kp: Pointer[UInt8, ImmutAnyOrigin],
    kr: Pointer[Float32, ImmutAnyOrigin],
    vp: Pointer[UInt8, ImmutAnyOrigin],
    vr: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    sc: Pointer[Float32, ImmutAnyOrigin],
) abi("C"):
    var raw = out_rot.unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[UInt8]()
    var ws = E8WorkspaceView(
        out_rot.unsafe_origin_cast[MutUntrackedOrigin](),
        out_rot.unsafe_origin_cast[MutUntrackedOrigin](),
        out_rot.unsafe_origin_cast[MutUntrackedOrigin](),
        Int32(4),
        Int32(64),
    )
    e8_decode_attn_gpu_kernel(
        q_rot, kp, kr, vp, vr, betas, cfg, sc, out_rot,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(4), Int64(8),
    )
    e8_decode_attn_splitk_gpu_kernel(
        q_rot, kp, kr, vp, vr, betas, cfg, sc, ws,
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(4), Int64(8),
    )
    e8_decode_attn_splitk_reduce_gpu_kernel(ws, cfg, out_rot, Int64(0), Int64(0), Int64(0))
    var t = _StubTensor(raw)
    var ctx = DeviceContext()
    try:
        MateE8DecodeAttnOp.execute["cpu"](t, t, t, t, t, t, t, t, t, ctx)
        MateE8DecodeAttnOp.execute["gpu"](t, t, t, t, t, t, t, t, t, ctx)
        MateE8DecodeAttnSplitKOp.execute["cpu"](t, t, t, t, t, t, t, t, t, t, t, t, ctx)
        MateE8DecodeAttnSplitKOp.execute["gpu"](t, t, t, t, t, t, t, t, t, t, t, t, ctx)
    except:
        pass
"""
    lib = _compile_mojo_with_harness(tmp_dir, MAX_OPS_DIR / "e8_ops.mojo", harness, "s4_e8")
    vp = ctypes.c_void_p
    c_ssize = ctypes.c_ssize_t
    lib.s4_e8_decode_single_cpu.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize,
    ]
    lib.s4_e8_decode_single_cpu.restype = None
    lib.mate_e8_decode_attn_splitk_cpu.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize,
    ]
    lib.mate_e8_decode_attn_splitk_cpu.restype = None
    return lib


@pytest.fixture(scope="module")
def sprint4_mate_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    tmp_dir = tmp_path_factory.mktemp("s4_mate")
    harness = """
struct _StubTensor(Input, Output, Tensor, TileTensorable):
    var raw: Pointer[UInt8, MutUntrackedOrigin]
    def __init__(out self, raw: Pointer[UInt8, MutUntrackedOrigin]):
        self.raw = raw
    def to_tile_tensor(self) -> extensibility._TileTensor:
        return extensibility._TileTensor(self.raw)


@export("s4_mate_read_bits_prmt_lop_vec")
def s4_mate_read_bits_prmt_lop_vec(
    stream: Pointer[UInt8, ImmutAnyOrigin],
    out_codes: Pointer[Int32, MutAnyOrigin],
    dim: Int,
    width: Int,
) abi("C"):
    for d in range(dim):
        out_codes.unsafe_store(d, Int32(_read_bits_le_prmt_lop(stream, d * width, width)))


@export("s4_mate_read_bits_le_vec")
def s4_mate_read_bits_le_vec(
    stream: Pointer[UInt8, ImmutAnyOrigin],
    out_codes: Pointer[Int32, MutAnyOrigin],
    dim: Int,
    width: Int,
) abi("C"):
    for d in range(dim):
        out_codes.unsafe_store(d, Int32(_read_bits_le(stream, d * width, width)))


@export("s4_mate_typecheck_all")
def s4_mate_typecheck_all(buf: Pointer[Float32, MutAnyOrigin]) abi("C"):
    var raw = buf.unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[UInt8]()
    var t = _StubTensor(raw)
    var ctx = DeviceContext()
    try:
        MateIsoQuantDecodeAttnV2Op.execute["cpu", Float32(0.125)](t, t, t, t, t, t, t, t, t, ctx)
        MateIsoQuantDecodeAttnV2Op.execute["gpu", Float32(0.125)](t, t, t, t, t, t, t, t, t, ctx)
    except:
        pass
"""
    lib = _compile_mojo_with_harness(tmp_dir, MAX_OPS_DIR / "mate_ops.mojo", harness, "s4_mate")
    vp = ctypes.c_void_p
    c_ssize = ctypes.c_ssize_t
    lib.s4_mate_read_bits_prmt_lop_vec.argtypes = [vp, vp, c_ssize, c_ssize]
    lib.s4_mate_read_bits_prmt_lop_vec.restype = None
    lib.s4_mate_read_bits_le_vec.argtypes = [vp, vp, c_ssize, c_ssize]
    lib.s4_mate_read_bits_le_vec.restype = None
    return lib


@pytest.fixture(scope="module")
def sprint4_gdn_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    tmp_dir = tmp_path_factory.mktemp("s4_gdn")
    harness = """
struct _StubTensor(Input, Output, Tensor, TileTensorable):
    var raw: Pointer[UInt8, MutUntrackedOrigin]
    def __init__(out self, raw: Pointer[UInt8, MutUntrackedOrigin]):
        self.raw = raw
    def to_tile_tensor(self) -> extensibility._TileTensor:
        return extensibility._TileTensor(self.raw)


@export("s4_gdn_typecheck_all")
def s4_gdn_typecheck_all(buf: Pointer[Float32, MutAnyOrigin]) abi("C"):
    var raw = buf.unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[UInt8]()
    var t = _StubTensor(raw)
    var ctx = DeviceContext()
    try:
        MateGdnDecodeStepOp.execute["cpu"](t, t, t, t, t, t, t, t, t, t, ctx)
        MateGdnDecodeStepOp.execute["gpu"](t, t, t, t, t, t, t, t, t, t, ctx)
        MateGdnPrefillChunkOp.execute["cpu"](t, t, t, t, t, t, t, t, t, t, ctx)
        MateGdnPrefillChunkOp.execute["gpu"](t, t, t, t, t, t, t, t, t, t, ctx)
        MateGdnStateFoldOp.execute["cpu"](t, t, t, t, t, t, t, ctx)
        MateGdnStateFoldOp.execute["gpu"](t, t, t, t, t, t, t, ctx)
    except:
        pass
"""
    lib = _compile_mojo_with_harness(tmp_dir, MAX_OPS_DIR / "gdn_ops.mojo", harness, "s4_gdn")
    vp = ctypes.c_void_p
    c_ssize = ctypes.c_ssize_t
    c_f32 = ctypes.c_float
    lib.mate_gdn_decode_step_cpu.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_f32,
    ]
    lib.mate_gdn_decode_step_cpu.restype = None
    lib.mate_gdn_prefill_chunk_cpu.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_f32,
    ]
    lib.mate_gdn_prefill_chunk_cpu.restype = None
    lib.mate_gdn_state_fold_cpu.argtypes = [
        vp, vp, vp, vp, vp, vp, vp,
        c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize,
    ]
    lib.mate_gdn_state_fold_cpu.restype = None
    lib.mate_gdn_state_pool_copy_cpu.argtypes = [
        vp, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize, c_ssize,
    ]
    lib.mate_gdn_state_pool_copy_cpu.restype = None
    return lib


# ---------------------------------------------------------------------------
# 1. Hygiene & Source Contract
# ---------------------------------------------------------------------------


def test_sprint4_m1_plain_ascii_and_hygiene():
    forbidden = "pre" + "set"
    for path in OWNED_FILES:
        assert path.is_file(), f"missing owned file: {path}"
        raw = path.read_bytes()
        non_ascii = [(idx, b) for idx, b in enumerate(raw) if b >= 128]
        assert not non_ascii, f"non-ASCII bytes in {path}: {non_ascii[:5]}"
        text = raw.decode("ascii")
        assert forbidden not in text.lower(), f"forbidden term in {path}"


def test_sprint4_m1_source_contracts():
    gemv_src = (MAX_OPS_DIR / "gemv_m1_ops.mojo").read_text(encoding="ascii")
    e8_src = (MAX_OPS_DIR / "e8_ops.mojo").read_text(encoding="ascii")
    mate_src = (MAX_OPS_DIR / "mate_ops.mojo").read_text(encoding="ascii")
    gdn_src = (MAX_OPS_DIR / "gdn_ops.mojo").read_text(encoding="ascii")

    # Gen-1 Delta Guard item 7: PDL + mutable-origin ld.global.nc guard across all 4 files
    mut_guard = "unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()"
    for name, src in [
        ("gemv_m1_ops.mojo", gemv_src),
        ("e8_ops.mojo", e8_src),
        ("mate_ops.mojo", mate_src),
        ("gdn_ops.mojo", gdn_src),
    ]:
        assert "max.gpu.primitives.grid_controls" in src, f"missing PDL import in {name}"
        assert "PDL" in src, f"missing PDL in {name}"
        assert "wait_on_dependent_grids" in src, f"missing wait_on_dependent_grids in {name}"
        assert "launch_dependent_grids" in src, f"missing launch_dependent_grids in {name}"
        assert mut_guard in src, f"missing mutable-origin PDL guard in {name}"

    # U24 specific symbols
    for name, src in [
        ("gemv_m1_ops.mojo", gemv_src),
        ("e8_ops.mojo", e8_src),
        ("mate_ops.mojo", mate_src),
    ]:
        assert "byte_permute" in src, f"missing byte_permute in {name}"
        assert "lop" in src, f"missing lop in {name}"

    assert "sh_red" not in gemv_src
    assert "struct SplitKPartition" in gemv_src
    assert "struct GemvWorkspaceView" in gemv_src
    assert "def _swiglu_epilogue_reg" in gemv_src
    assert '@extensibility.register("mate_trellis_gemv_m1_swiglu")' in gemv_src

    assert "struct E8SplitKPartition" in e8_src
    assert "struct E8WorkspaceView" in e8_src
    assert '@extensibility.register("mate_e8_decode_attn_splitk")' in e8_src

    assert "comptime MATE_MAX_OP_ABI_VERSION = 2" in mate_src
    assert "struct SplitKPartition" in mate_src
    assert "struct TrellisWorkspaceView" in mate_src
    assert '@extensibility.register("mate_isoquant_decode_attn_v2")' in mate_src

    assert "comptime GDN_PREFILL_CHUNK = 256" in gdn_src
    assert "struct GdnStatePoolView" in gdn_src
    assert "struct GdnRingBufferView" in gdn_src
    assert '@extensibility.register("mate_gdn_decode_step")' in gdn_src
    assert '@extensibility.register("mate_gdn_prefill_chunk")' in gdn_src
    assert '@extensibility.register("mate_gdn_state_fold")' in gdn_src
    assert "log_cumsum" not in gdn_src

    # Verify MAX Output-before-Input parameter ordering in MateE8DecodeAttnSplitKOp.execute
    splitk_idx = e8_src.index("struct MateE8DecodeAttnSplitKOp:")
    splitk_sig_end = e8_src.index(") raises:", splitk_idx)
    splitk_sig = e8_src[splitk_idx:splitk_sig_end]
    out_positions = [
        splitk_sig.index(name)
        for name in ("out_rot:", "partial_out:", "partial_m:", "partial_l:")
    ]
    in_positions = [
        splitk_sig.index(name)
        for name in ("q_rot:", "k_packed:", "k_rms:", "v_packed:", "v_rms:", "betas:", "cfg:", "attn_scale:")
    ]
    assert max(out_positions) < min(in_positions), (
        "MateE8DecodeAttnSplitKOp.execute must declare all Output tensors before all Input tensors"
    )


def test_sprint4_m1_all_mojo_files_compile_gpu_and_cpu(
    sprint4_gemv_lib: ctypes.CDLL,
    sprint4_e8_lib: ctypes.CDLL,
    sprint4_mate_lib: ctypes.CDLL,
    sprint4_gdn_lib: ctypes.CDLL,
):
    assert hasattr(sprint4_gemv_lib, "s4_gemv_typecheck_all")
    assert hasattr(sprint4_gemv_lib, "mate_trellis_gemv_m1_swiglu_cpu")
    assert hasattr(sprint4_gemv_lib, "mate_gemv_splitk_partition_cpu")
    assert hasattr(sprint4_e8_lib, "s4_e8_typecheck_all")
    assert hasattr(sprint4_e8_lib, "mate_e8_decode_attn_splitk_cpu")
    assert hasattr(sprint4_mate_lib, "s4_mate_typecheck_all")
    assert hasattr(sprint4_gdn_lib, "s4_gdn_typecheck_all")
    assert hasattr(sprint4_gdn_lib, "mate_gdn_decode_step_cpu")
    assert hasattr(sprint4_gdn_lib, "mate_gdn_prefill_chunk_cpu")
    assert hasattr(sprint4_gdn_lib, "mate_gdn_state_fold_cpu")
    assert hasattr(sprint4_gdn_lib, "mate_gdn_state_pool_copy_cpu")


# ---------------------------------------------------------------------------
# 2. U24 Numerical Parity: Fused Register-Only SwiGLU + SplitKPartition + E8 Split-K
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("in_features,expected_b", [(192, 64), (256, 128)])
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("batch_m", [1, 4, 8])
def test_u24_trellis_gemv_m1_swiglu_parity(
    sprint4_gemv_lib: ctypes.CDLL,
    in_features: int,
    expected_b: int,
    bits: int,
    batch_m: int,
):
    torch.manual_seed(100 + expected_b + bits * 10 + batch_m)
    out_half = 16
    out_interleaved = out_half * 2

    lin = torch.nn.Linear(in_features, out_interleaved, bias=False)
    with torch.no_grad():
        lin.weight.mul_(0.25)

    tl = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=10, seed=bits)
    assert tl.subspace_dim == expected_b
    x = torch.randn(batch_m, in_features, dtype=torch.float32)

    with torch.no_grad():
        y_full = tl(x)
    y_ref = F.silu(y_full[:, 0::2]) * y_full[:, 1::2]

    x_rot = _fwht_torch_subspace(
        x.contiguous(), tl.signs_in, tl.subspace_dim, inverse=False
    ).contiguous()
    sv = _build_state_vals_1024(tl.lut_f32, tl.trellis_depth, tl.a0, tl.a1).contiguous()
    cfg = torch.tensor(
        [
            int(tl.bits),
            int(tl.trellis_depth),
            int(tl.a0),
            int(tl.a1),
            int(tl.out_features),
            int(tl.padded_in),
            int(tl.subspace_dim),
        ],
        dtype=torch.int32,
    ).contiguous()

    y_out = torch.empty(batch_m, out_half, dtype=torch.float32)
    sprint4_gemv_lib.mate_trellis_gemv_m1_swiglu_cpu(
        y_out.data_ptr(),
        x_rot.data_ptr(),
        tl.packed.contiguous().data_ptr(),
        tl.tile_scales.to(torch.float32).contiguous().data_ptr(),
        sv.data_ptr(),
        cfg.data_ptr(),
        batch_m,
    )
    torch.testing.assert_close(y_out, y_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "n_groups,max_partitions",
    [(1, 4), (3, 8), (8, 4), (17, 4), (64, 8)],
)
def test_u24_splitk_partition_static_grid(
    sprint4_gemv_lib: ctypes.CDLL,
    n_groups: int,
    max_partitions: int,
):
    out_meta = torch.zeros(3, dtype=torch.int32)
    out_ranges = torch.zeros(max_partitions, 3, dtype=torch.int32)
    sprint4_gemv_lib.mate_gemv_splitk_partition_cpu(
        out_ranges.data_ptr(),
        out_meta.data_ptr(),
        n_groups,
        max_partitions,
    )
    assert int(out_meta[0]) == max_partitions
    active_p = int(out_meta[1])
    assert 1 <= active_p <= min(n_groups, max_partitions)

    covered = []
    for p in range(max_partitions):
        is_act = int(out_ranges[p, 0])
        s, e = int(out_ranges[p, 1]), int(out_ranges[p, 2])
        if p < active_p:
            assert is_act == 1
            assert s < e
            covered.extend(range(s, e))
        else:
            assert is_act == 0
            assert s == e
    assert covered == list(range(n_groups))


@pytest.mark.parametrize("seq_len", [3, 17, 64])
@pytest.mark.parametrize("max_partitions", [1, 4, 8])
def test_u24_e8_decode_attn_splitk_parity(
    sprint4_e8_lib: ctypes.CDLL,
    seq_len: int,
    max_partitions: int,
):
    torch.manual_seed(42 + seq_len * 7 + max_partitions)
    bsz, n_qh, n_kvh, dim = 2, 4, 2, 64
    rate_cfg = E8_RATE_CONFIGS["3.0"]
    cache = E8LatticeKVCache(
        n_kv_heads=n_kvh,
        head_dim=dim,
        max_seq_len=seq_len,
        batch_size=bsz,
        rate="3.0",
        device="cpu",
    )
    k_in = torch.randn(bsz, seq_len, n_kvh, dim, dtype=torch.float32)
    v_in = torch.randn(bsz, seq_len, n_kvh, dim, dtype=torch.float32)
    cache.append(k_in, v_in)

    q_rot = torch.randn(bsz, n_qh, dim, dtype=torch.float32).contiguous()
    k_packed = cache.k_packed[:, :, :seq_len, :].contiguous()
    v_packed = cache.v_packed[:, :, :seq_len, :].contiguous()
    k_rms = cache.k_rms[:, :, :seq_len].to(torch.float32).contiguous()
    v_rms = cache.v_rms[:, :, :seq_len].to(torch.float32).contiguous()
    betas = torch.tensor(rate_cfg.betas, dtype=torch.float32).contiguous()

    cfg_t = torch.tensor(
        [rate_cfg.q, rate_cfg.bits_per_block, seq_len, n_qh // n_kvh],
        dtype=torch.int32,
    ).contiguous()
    scale_t = torch.tensor([dim ** -0.5], dtype=torch.float32).contiguous()

    out_ref = torch.empty(bsz, n_qh, dim, dtype=torch.float32)
    out_splitk = torch.empty(bsz, n_qh, dim, dtype=torch.float32)
    bpv_k = int(k_packed.shape[-1])
    bpv_v = int(v_packed.shape[-1])

    sprint4_e8_lib.s4_e8_decode_single_cpu(
        out_ref.data_ptr(),
        q_rot.data_ptr(),
        k_packed.data_ptr(),
        k_rms.data_ptr(),
        v_packed.data_ptr(),
        v_rms.data_ptr(),
        betas.data_ptr(),
        cfg_t.data_ptr(),
        scale_t.data_ptr(),
        bsz, n_qh, n_kvh, seq_len, bpv_k, bpv_v, dim, 4, 8,
    )
    sprint4_e8_lib.mate_e8_decode_attn_splitk_cpu(
        out_splitk.data_ptr(),
        q_rot.data_ptr(),
        k_packed.data_ptr(),
        k_rms.data_ptr(),
        v_packed.data_ptr(),
        v_rms.data_ptr(),
        betas.data_ptr(),
        cfg_t.data_ptr(),
        scale_t.data_ptr(),
        bsz, n_qh, n_kvh, seq_len, bpv_k, bpv_v, dim, max_partitions, 4, 8,
    )
    torch.testing.assert_close(out_splitk, out_ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. U33 Numerical Parity: GDN Decode, CHUNK=256 Chunked Prefill, FP32 Ring Fold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bsz,hk,hv,dk,dv",
    [(2, 2, 4, 64, 64), (1, 2, 4, 128, 128)],
)
def test_u33_gdn_decode_step_parity(
    sprint4_gdn_lib: ctypes.CDLL,
    bsz: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
):
    torch.manual_seed(700 + bsz * 13 + dk)
    key_dim = hk * dk
    val_dim = hv * dv
    norm_eps = 1e-6

    qkv = torch.randn(bsz, key_dim * 2 + val_dim, dtype=torch.float32).contiguous()
    z = torch.randn(bsz, hv, dv, dtype=torch.float32).contiguous()
    a = torch.randn(bsz, hv, dtype=torch.float32).contiguous()
    b = torch.randn(bsz, hv, dtype=torch.float32).contiguous()
    a_log = torch.randn(hv, dtype=torch.float32).contiguous() * 0.5
    dt_bias = torch.randn(hv, dtype=torch.float32).contiguous() * 0.2
    norm_w = (torch.randn(dv, dtype=torch.float32) * 0.1 + 1.0).contiguous()

    state_ref = torch.randn(bsz, hv, dk, dv, dtype=torch.float32).contiguous() * 0.1
    out_ref = gdn_decode_step_ref(
        qkv, z, a, b, a_log, dt_bias, norm_w, state_ref,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, norm_eps=norm_eps,
    )

    # Place states into a larger FP32 state pool with non-trivial slot_indices
    num_slots = bsz + 3
    slot_indices = torch.tensor([num_slots - 1 - i for i in range(bsz)], dtype=torch.int32).contiguous()
    state_pool = torch.zeros(num_slots, hv, dk, dv, dtype=torch.float32).contiguous()
    # Re-create initial state before ref mutated it
    torch.manual_seed(700 + bsz * 13 + dk)
    _ = torch.randn(bsz, key_dim * 2 + val_dim, dtype=torch.float32)
    _ = torch.randn(bsz, hv, dv, dtype=torch.float32)
    _ = torch.randn(bsz, hv, dtype=torch.float32)
    _ = torch.randn(bsz, hv, dtype=torch.float32)
    _ = torch.randn(hv, dtype=torch.float32)
    _ = torch.randn(hv, dtype=torch.float32)
    _ = torch.randn(dv, dtype=torch.float32)
    state_init = torch.randn(bsz, hv, dk, dv, dtype=torch.float32).contiguous() * 0.1
    for i in range(bsz):
        state_pool[int(slot_indices[i])].copy_(state_init[i])

    out_mojo = torch.empty(bsz, val_dim, dtype=torch.float32)
    sprint4_gdn_lib.mate_gdn_decode_step_cpu(
        out_mojo.data_ptr(),
        state_pool.data_ptr(),
        qkv.data_ptr(),
        z.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        norm_w.data_ptr(),
        slot_indices.data_ptr(),
        bsz, num_slots, hk, hv, dk, dv, 1, norm_eps,
    )
    torch.testing.assert_close(out_mojo, out_ref, atol=1e-5, rtol=1e-5)
    for i in range(bsz):
        torch.testing.assert_close(state_pool[int(slot_indices[i])], state_ref[i], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("seq_len", [1, 17, 256, 300])
def test_u33_gdn_chunked_prefill_parity(
    sprint4_gdn_lib: ctypes.CDLL,
    seq_len: int,
):
    torch.manual_seed(900 + seq_len)
    bsz, hk, hv, dk, dv = 1, 2, 4, 32, 32
    key_dim = hk * dk
    val_dim = hv * dv
    norm_eps = 1e-6

    qkv = torch.randn(bsz, seq_len, key_dim * 2 + val_dim, dtype=torch.float32).contiguous()
    z = torch.randn(bsz, seq_len, hv, dv, dtype=torch.float32).contiguous()
    a = torch.randn(bsz, seq_len, hv, dtype=torch.float32).contiguous()
    b = torch.randn(bsz, seq_len, hv, dtype=torch.float32).contiguous()
    a_log = torch.randn(hv, dtype=torch.float32).contiguous() * 0.3
    dt_bias = torch.randn(hv, dtype=torch.float32).contiguous() * 0.1
    norm_w = (torch.randn(dv, dtype=torch.float32) * 0.1 + 1.0).contiguous()

    state_init = torch.randn(bsz, hv, dk, dv, dtype=torch.float32).contiguous() * 0.05
    state_ref = state_init.clone()
    out_ref_steps = []
    for t in range(seq_len):
        yt = gdn_decode_step_ref(
            qkv[:, t], z[:, t], a[:, t], b[:, t], a_log, dt_bias, norm_w, state_ref,
            num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, norm_eps=norm_eps,
        )
        out_ref_steps.append(yt)
    out_ref = torch.stack(out_ref_steps, dim=1)

    state_mojo = state_init.clone().contiguous()
    slot_indices = torch.arange(bsz, dtype=torch.int32).contiguous()
    out_mojo = torch.empty(bsz, seq_len, val_dim, dtype=torch.float32)
    sprint4_gdn_lib.mate_gdn_prefill_chunk_cpu(
        out_mojo.data_ptr(),
        state_mojo.data_ptr(),
        qkv.data_ptr(),
        z.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        norm_w.data_ptr(),
        slot_indices.data_ptr(),
        bsz, seq_len, bsz, hk, hv, dk, dv, 1, norm_eps,
    )
    torch.testing.assert_close(out_mojo, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(state_mojo, state_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n_accept", [0, 1, 4, 7])
def test_u33_gdn_fp32_state_pool_ring_fold_and_copy(
    sprint4_gdn_lib: ctypes.CDLL,
    n_accept: int,
):
    torch.manual_seed(1200 + n_accept)
    bsz, num_slots, ring_len, hv, dk, dv = 2, 4, 8, 4, 32, 32

    k_ring = torch.randn(bsz, ring_len, hv, dk, dtype=torch.float32)
    k_ring = (k_ring * torch.rsqrt((k_ring * k_ring).sum(dim=-1, keepdim=True) + 1e-6)).contiguous()
    v_ring = torch.randn(bsz, ring_len, hv, dv, dtype=torch.float32).contiguous()
    decay_ring = torch.sigmoid(torch.randn(bsz, ring_len, hv, dtype=torch.float32)).contiguous()
    beta_ring = torch.sigmoid(torch.randn(bsz, ring_len, hv, dtype=torch.float32)).contiguous()
    n_accept_t = torch.tensor([n_accept, min(n_accept + 1, ring_len)], dtype=torch.int32).contiguous()
    slot_indices = torch.tensor([2, 0], dtype=torch.int32).contiguous()

    state_pool = torch.randn(num_slots, hv, dk, dv, dtype=torch.float32).contiguous() * 0.1
    state_ref = state_pool.clone()
    for b_idx in range(bsz):
        slot = int(slot_indices[b_idx])
        steps = int(n_accept_t[b_idx])
        for r in range(steps):
            s = state_ref[slot] * decay_ring[b_idx, r, :, None, None]
            kv_mem = (s * k_ring[b_idx, r].unsqueeze(-1)).sum(dim=-2)
            delta = (v_ring[b_idx, r] - kv_mem) * beta_ring[b_idx, r].unsqueeze(-1)
            state_ref[slot] = s + k_ring[b_idx, r].unsqueeze(-1) * delta.unsqueeze(-2)

    sprint4_gdn_lib.mate_gdn_state_fold_cpu(
        state_pool.data_ptr(),
        k_ring.data_ptr(),
        v_ring.data_ptr(),
        decay_ring.data_ptr(),
        beta_ring.data_ptr(),
        n_accept_t.data_ptr(),
        slot_indices.data_ptr(),
        bsz, num_slots, ring_len, hv, dk, dv, 1,
    )
    torch.testing.assert_close(state_pool, state_ref, atol=1e-5, rtol=1e-5)

    # Test FP32 state pool snapshot/copy between slots
    sprint4_gdn_lib.mate_gdn_state_pool_copy_cpu(
        state_pool.data_ptr(), 2, 3, num_slots, hv, dk, dv
    )
    torch.testing.assert_close(state_pool[3], state_pool[2], atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 4. U33 Python MAX 26.7 custom.declare() Glue & Non-MAX Fallback
# ---------------------------------------------------------------------------


def test_u33_python_max_glue_non_max_fallback(monkeypatch: pytest.MonkeyPatch):
    bridge.reset_max_ops_cache()
    monkeypatch.delenv("MATE_DISABLE_MAX_OPS", raising=False)

    # In a non-MAX environment (where max is not installed), all loaders return None cleanly.
    assert bridge.get_max_gpu_ops() is None
    assert bridge.declare_max_custom_ops() is None
    assert bridge.get_max_declared_op("mate_gdn_decode_step") is None
    assert bridge.get_max_gdn_ops() is None
    assert len(bridge.MAX_DECLARED_OP_SPECS) == 13
    assert bridge.MAX_DECLARED_OP_SPECS["mate_isoquant_decode_attn_v2"]["attrs"] == {
        "attn_scale": "float32"
    }
    assert bridge.MAX_DECLARED_OP_SPECS["mate_gdn_decode_step"]["attrs"] == {
        "norm_eps": "float32"
    }


def test_u33_python_max_glue_disable_env_toggle(monkeypatch: pytest.MonkeyPatch):
    bridge.reset_max_ops_cache()
    monkeypatch.setenv("MATE_DISABLE_MAX_OPS", "1")
    assert bridge.get_max_gpu_ops() is None
    assert bridge.declare_max_custom_ops() is None
    assert bridge.get_max_declared_op("mate_trellis_gemv_m1_swiglu") is None
    assert bridge.get_max_gdn_ops() is None
    bridge.reset_max_ops_cache()


def test_u33_python_max_glue_mocked_custom_declare(monkeypatch: pytest.MonkeyPatch):
    bridge.reset_max_ops_cache()
    monkeypatch.delenv("MATE_DISABLE_MAX_OPS", raising=False)

    calls: list[dict[str, object]] = []

    def fake_declare(name: str, **kwargs: object) -> dict[str, object]:
        rec = {"name": name, **kwargs}
        calls.append(rec)
        return rec

    mod_max = types.ModuleType("max")
    mod_exp = types.ModuleType("max.experimental")
    mod_custom = types.ModuleType("max.experimental.custom")
    mod_custom.declare = fake_declare  # type: ignore[attr-defined]
    mod_exp.custom = mod_custom  # type: ignore[attr-defined]
    mod_max.experimental = mod_exp  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "max", mod_max)
    monkeypatch.setitem(sys.modules, "max.experimental", mod_exp)
    monkeypatch.setitem(sys.modules, "max.experimental.custom", mod_custom)

    try:
        ops = bridge.declare_max_custom_ops()
        assert ops is not None
        assert set(ops.keys()) == set(bridge.MAX_DECLARED_OP_SPECS.keys())
        assert len(calls) == len(bridge.MAX_DECLARED_OP_SPECS)

        # Verify caching (second call does not re-declare)
        ops_cached = bridge.declare_max_custom_ops()
        assert ops_cached is ops
        assert len(calls) == len(bridge.MAX_DECLARED_OP_SPECS)

        # Verify native Float32 attr forwarding
        iso_v2 = bridge.get_max_declared_op("mate_isoquant_decode_attn_v2")
        assert iso_v2 is not None
        assert iso_v2["attrs"] == {"attn_scale": "float32"}

        # Verify get_max_gdn_ops returns all 3 GDN ops
        gdn_ops = bridge.get_max_gdn_ops()
        assert gdn_ops is not None
        assert set(gdn_ops.keys()) == {"decode_step", "prefill_chunk", "state_fold"}
        assert gdn_ops["decode_step"]["attrs"] == {"norm_eps": "float32"}
        assert gdn_ops["prefill_chunk"]["attrs"] == {"norm_eps": "float32"}
    finally:
        bridge.reset_max_ops_cache()


# ---------------------------------------------------------------------------
# 5. Iteration 2 Regression Tests (Fixes 1-5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim,n_bytes", [(64, 24), (128, 48)])
def test_u24_read_bits_le_prmt_lop_tight_buffer_no_oob(
    sprint4_mate_lib: ctypes.CDLL,
    dim: int,
    n_bytes: int,
):
    """Verify _read_bits_le_prmt_lop never reads past the exact end of a tight buffer."""
    torch.manual_seed(2026 + dim)
    raw_bytes = bytes(torch.randint(0, 256, (n_bytes,), dtype=torch.uint8).tolist())

    page_size = mmap.PAGESIZE
    buf = mmap.mmap(-1, 2 * page_size)
    libc = ctypes.CDLL(None)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.mprotect.restype = ctypes.c_int

    base_addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    # Place the tight n_bytes slice right up against the PROT_NONE guard page.
    offset = page_size - n_bytes
    assert (base_addr + offset) % 4 == 0
    buf[offset:page_size] = raw_bytes

    out_prmt = torch.empty(dim, dtype=torch.int32)
    out_scalar = torch.empty(dim, dtype=torch.int32)
    try:
        rc = libc.mprotect(base_addr + page_size, page_size, 0)
        assert rc == 0, "mprotect PROT_NONE guard page setup failed"
        sprint4_mate_lib.s4_mate_read_bits_prmt_lop_vec(
            base_addr + offset, out_prmt.data_ptr(), dim, 3
        )
        sprint4_mate_lib.s4_mate_read_bits_le_vec(
            base_addr + offset, out_scalar.data_ptr(), dim, 3
        )
    finally:
        libc.mprotect(base_addr + page_size, page_size, 3)
        buf.close()

    torch.testing.assert_close(out_prmt, out_scalar, atol=0, rtol=0)
    # Also verify against pure Python bit extraction on all elements including final elements.
    bitstream = int.from_bytes(raw_bytes, byteorder="little")
    expected = torch.tensor([(bitstream >> (3 * d)) & 0x7 for d in range(dim)], dtype=torch.int32)
    torch.testing.assert_close(out_prmt, expected, atol=0, rtol=0)


def test_u24_e8_decode_attn_splitk_max_partitions_gt_64(
    sprint4_e8_lib: ctypes.CDLL,
):
    """Verify _e8_decode_attn_splitk_cpu clamps max_partitions > 64 without stack overflow."""
    torch.manual_seed(4242)
    bsz, n_qh, n_kvh, dim, seq_len = 1, 4, 2, 64, 96
    max_partitions = 128
    rate_cfg = E8_RATE_CONFIGS["3.0"]
    cache = E8LatticeKVCache(
        n_kv_heads=n_kvh,
        head_dim=dim,
        max_seq_len=seq_len,
        batch_size=bsz,
        rate="3.0",
        device="cpu",
    )
    k_in = torch.randn(bsz, seq_len, n_kvh, dim, dtype=torch.float32)
    v_in = torch.randn(bsz, seq_len, n_kvh, dim, dtype=torch.float32)
    cache.append(k_in, v_in)

    q_rot = torch.randn(bsz, n_qh, dim, dtype=torch.float32).contiguous()
    k_packed = cache.k_packed[:, :, :seq_len, :].contiguous()
    v_packed = cache.v_packed[:, :, :seq_len, :].contiguous()
    k_rms = cache.k_rms[:, :, :seq_len].to(torch.float32).contiguous()
    v_rms = cache.v_rms[:, :, :seq_len].to(torch.float32).contiguous()
    betas = torch.tensor(rate_cfg.betas, dtype=torch.float32).contiguous()
    cfg_t = torch.tensor(
        [rate_cfg.q, rate_cfg.bits_per_block, seq_len, n_qh // n_kvh],
        dtype=torch.int32,
    ).contiguous()
    scale_t = torch.tensor([dim ** -0.5], dtype=torch.float32).contiguous()

    out_ref = torch.empty(bsz, n_qh, dim, dtype=torch.float32)
    out_splitk = torch.empty(bsz, n_qh, dim, dtype=torch.float32)
    bpv_k = int(k_packed.shape[-1])
    bpv_v = int(v_packed.shape[-1])

    sprint4_e8_lib.s4_e8_decode_single_cpu(
        out_ref.data_ptr(),
        q_rot.data_ptr(),
        k_packed.data_ptr(),
        k_rms.data_ptr(),
        v_packed.data_ptr(),
        v_rms.data_ptr(),
        betas.data_ptr(),
        cfg_t.data_ptr(),
        scale_t.data_ptr(),
        bsz, n_qh, n_kvh, seq_len, bpv_k, bpv_v, dim, 4, 8,
    )
    sprint4_e8_lib.mate_e8_decode_attn_splitk_cpu(
        out_splitk.data_ptr(),
        q_rot.data_ptr(),
        k_packed.data_ptr(),
        k_rms.data_ptr(),
        v_packed.data_ptr(),
        v_rms.data_ptr(),
        betas.data_ptr(),
        cfg_t.data_ptr(),
        scale_t.data_ptr(),
        bsz, n_qh, n_kvh, seq_len, bpv_k, bpv_v, dim, max_partitions, 4, 8,
    )
    assert torch.isfinite(out_splitk).all()
    torch.testing.assert_close(out_splitk, out_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "case_name,seq_len,a0_val,a_rest_val,a_log_val",
    [
        ("cancellation_a0_1000", 4, 1000.0, -10.0, 10.0),
        ("neg_inf_a0_1e5_alog_80", 4, 1e5, 0.0, 80.0),
        ("chunk256_large_a_50", 256, 50.0, -5.0, 4.0),
    ],
)
def test_u33_gdn_chunked_prefill_extreme_decays_no_nan_or_cancellation(
    sprint4_gdn_lib: ctypes.CDLL,
    case_name: str,
    seq_len: int,
    a0_val: float,
    a_rest_val: float,
    a_log_val: float,
):
    """Verify GDN chunked prefill matches single-step decode under extreme decay magnitudes."""
    torch.manual_seed(3300 + seq_len)
    bsz, hk, hv, dk, dv = 1, 2, 4, 32, 32
    key_dim = hk * dk
    val_dim = hv * dv
    norm_eps = 1e-6

    qkv = torch.randn(bsz, seq_len, key_dim * 2 + val_dim, dtype=torch.float32).contiguous()
    z = torch.randn(bsz, seq_len, hv, dv, dtype=torch.float32).contiguous()
    a = torch.full((bsz, seq_len, hv), a_rest_val, dtype=torch.float32)
    if seq_len == 256:
        a[:, :255, :] = a0_val
        a[:, 255, :] = a_rest_val
    else:
        a[:, 0, :] = a0_val
    a = a.contiguous()
    b = torch.randn(bsz, seq_len, hv, dtype=torch.float32).contiguous()
    a_log = torch.full((hv,), a_log_val, dtype=torch.float32).contiguous()
    dt_bias = torch.zeros(hv, dtype=torch.float32).contiguous()
    norm_w = (torch.randn(dv, dtype=torch.float32) * 0.1 + 1.0).contiguous()

    state_init = torch.randn(bsz, hv, dk, dv, dtype=torch.float32).contiguous() * 0.05
    state_ref = state_init.clone()
    out_ref_steps = []
    for t in range(seq_len):
        yt = gdn_decode_step_ref(
            qkv[:, t], z[:, t], a[:, t], b[:, t], a_log, dt_bias, norm_w, state_ref,
            num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv, norm_eps=norm_eps,
        )
        out_ref_steps.append(yt)
    out_ref = torch.stack(out_ref_steps, dim=1)

    state_mojo = state_init.clone().contiguous()
    slot_indices = torch.arange(bsz, dtype=torch.int32).contiguous()
    out_mojo = torch.empty(bsz, seq_len, val_dim, dtype=torch.float32)
    sprint4_gdn_lib.mate_gdn_prefill_chunk_cpu(
        out_mojo.data_ptr(),
        state_mojo.data_ptr(),
        qkv.data_ptr(),
        z.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        norm_w.data_ptr(),
        slot_indices.data_ptr(),
        bsz, seq_len, bsz, hk, hv, dk, dv, 1, norm_eps,
    )
    assert torch.isfinite(out_mojo).all(), f"{case_name}: non-finite out_mojo"
    assert torch.isfinite(state_mojo).all(), f"{case_name}: non-finite state_mojo"
    torch.testing.assert_close(out_mojo, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(state_mojo, state_ref, atol=1e-4, rtol=1e-4)


def test_u33_python_max_glue_partial_none_falls_back_to_custom_op_lib(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify get_max_declared_op falls back to get_max_gpu_ops when a declared op is None."""
    bridge.reset_max_ops_cache()
    monkeypatch.delenv("MATE_DISABLE_MAX_OPS", raising=False)

    def fake_declare(name: str, **kwargs: object) -> object | None:
        if name == "mate_gdn_state_fold":
            return None
        return {"name": name, "source": "declare"}

    mod_max = types.ModuleType("max")
    mod_exp = types.ModuleType("max.experimental")
    mod_custom = types.ModuleType("max.experimental.custom")
    mod_custom.declare = fake_declare  # type: ignore[attr-defined]
    mod_exp.custom = mod_custom  # type: ignore[attr-defined]
    mod_max.experimental = mod_exp  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "max", mod_max)
    monkeypatch.setitem(sys.modules, "max.experimental", mod_exp)
    monkeypatch.setitem(sys.modules, "max.experimental.custom", mod_custom)

    fallback_fold = {"name": "mate_gdn_state_fold", "source": "CustomOpLibrary"}
    fake_lib = types.SimpleNamespace(mate_gdn_state_fold=fallback_fold)
    monkeypatch.setattr(bridge, "get_max_gpu_ops", lambda: fake_lib)

    try:
        op_fold = bridge.get_max_declared_op("mate_gdn_state_fold")
        assert op_fold is fallback_fold

        gdn_ops = bridge.get_max_gdn_ops()
        assert gdn_ops is not None
        assert gdn_ops["state_fold"] is fallback_fold
        assert gdn_ops["decode_step"]["source"] == "declare"
        assert gdn_ops["prefill_chunk"]["source"] == "declare"
    finally:
        bridge.reset_max_ops_cache()

