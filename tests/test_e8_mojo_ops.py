"""Tests and CPU benchmark for native Mojo E8 nested-lattice KV decode attention."""
from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mate.e8_kv import (
    E8_RATE_CONFIGS,
    E8LatticeKVCache,
    E8RateConfig,
    _E8_G_CPU,
    _E8_G_INV_CPU,
    _decode_e8_blocks,
    _encode_e8_blocks,
    _pack_e8_payload,
    _rotate_forward,
    _rotate_inverse,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_E8_MOJO_PATH = REPO_ROOT / "max_ops" / "e8_ops.mojo"

# q=4 configs for 16-bit (2.0 bpw) and 19-bit (2.375 bpw) E8 decode testing.
_E8_Q4_BPB16 = E8RateConfig(
    name="2.0",
    q=4,
    bits_per_block=16,
    betas=(0.625, 0.625, 0.625, 0.625, 0.625, 0.625, 0.625, 0.625),
)
_E8_Q4_BPB19 = E8RateConfig(
    name="2.375",
    q=4,
    bits_per_block=19,
    betas=(0.45, 0.56, 0.68, 0.82, 0.96, 1.12, 1.28, 1.45),
)


def _find_mojo_bin() -> str:
    venv_mojo = Path(sys.executable).parent / "mojo"
    if venv_mojo.is_file():
        return str(venv_mojo)
    found = shutil.which("mojo")
    if found:
        return found
    raise RuntimeError("mojo compiler not found in venv or on PATH")


def _write_max_e8_stubs(stub_root: Path) -> None:
    """Create minimal MAX 26.7 stub modules so Mojo 1.2 compiles max_ops/e8_ops.mojo."""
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
def shuffle_xor(val: SIMD, offset: UInt32) -> type_of(val):
    return val


def shuffle_down(val: SIMD, offset: UInt32) -> type_of(val):
    return val


def shuffle_idx(val: SIMD, offset: UInt32) -> type_of(val):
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


def _pack_e8_any(codes: torch.Tensor, beta_idx: torch.Tensor, cfg: E8RateConfig) -> torch.Tensor:
    """Pack E8 codes for bpb in {16, 19, 24, 27, 32}."""
    if cfg.bits_per_block in (24, 27, 32):
        return _pack_e8_payload(codes, beta_idx, cfg)
    shape = codes.shape
    c = codes.reshape(-1).to(torch.int64)
    b = beta_idx.reshape(-1).to(torch.int64)
    n_blocks = shape[-1]
    c_bytes = torch.stack(
        ((c & 0xFF).to(torch.uint8), ((c >> 8) & 0xFF).to(torch.uint8)),
        dim=-1,
    ).reshape(*shape[:-1], n_blocks * 2)
    if cfg.bits_per_block == 16:
        return c_bytes
    if cfg.bits_per_block == 19:
        b_grid = b.reshape(*shape[:-1], n_blocks)
        pad_g = (8 - (n_blocks % 8)) % 8
        if pad_g:
            b_grid = F.pad(b_grid, (0, pad_g))
        b_grp = b_grid.reshape(*shape[:-1], -1, 8)
        shifts = torch.arange(8, dtype=torch.int64, device=c.device) * 3
        b24 = ((b_grp & 0x7) << shifts).sum(dim=-1)
        b_bytes = torch.stack(
            (
                (b24 & 0xFF).to(torch.uint8),
                ((b24 >> 8) & 0xFF).to(torch.uint8),
                ((b24 >> 16) & 0xFF).to(torch.uint8),
            ),
            dim=-1,
        ).reshape(*shape[:-1], -1)
        return torch.cat((c_bytes, b_bytes), dim=-1)
    raise ValueError(f"unsupported bits_per_block={cfg.bits_per_block}")


@pytest.fixture(scope="module")
def e8_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    out_dir = tmp_path_factory.mktemp("e8_mojo_lib")
    so_path = out_dir / "libe8_kv.so"
    cmd = [
        _find_mojo_bin(),
        "build",
        "--emit",
        "shared-lib",
        "-O3",
        "-I",
        str(REPO_ROOT / "mojo"),
        str(REPO_ROOT / "mojo" / "e8_kv.mojo"),
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))

    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    f32 = ctypes.c_float

    lib.mate_e8_decode_attn_f32.argtypes = [
        vp,  # q_rot
        vp,  # k_packed
        vp,  # k_rms
        vp,  # v_packed
        vp,  # v_rms
        vp,  # betas
        vp,  # out_rot
        i64,  # seq_len
        i64,  # padded_dim
        i64,  # q_mod
        i64,  # bits_per_block
        f32,  # attn_scale
    ]
    lib.mate_e8_decode_attn_f32.restype = None

    lib.mate_e8_decode_block_f32.argtypes = [
        i32,  # code
        f32,  # beta
        f32,  # rms
        i64,  # q_mod
        vp,  # out_vals
    ]
    lib.mate_e8_decode_block_f32.restype = None
    return lib


@pytest.fixture(scope="module")
def max_e8_lib(tmp_path_factory: pytest.TempPathFactory) -> tuple[ctypes.CDLL, str]:
    """Compile max_ops/e8_ops.mojo (GPU + CPU paths) with Mojo 1.2 and load C-ABI."""
    tmp_dir = tmp_path_factory.mktemp("max_e8_mojo_build")
    _write_max_e8_stubs(tmp_dir)

    src_text = MAX_E8_MOJO_PATH.read_text(encoding="ascii")
    stripped = (
        "\n".join(
            line
            for line in src_text.splitlines()
            if not line.strip().startswith("@extensibility.register(")
        )
        + "\n"
    )
    stripped += """
struct _StubTensor(Input, Output, Tensor, TileTensorable):
    var _tt: extensibility._TileTensor

    def __init__(out self, ptr: Pointer[UInt8, MutUntrackedOrigin]):
        self._tt = extensibility._TileTensor(ptr)

    def to_tile_tensor(self) -> extensibility._TileTensor:
        return self._tt.copy()


@export("max_e8_typecheck_gpu")
def _max_e8_typecheck_gpu(
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    out_rot: Pointer[Float32, MutAnyOrigin],
    batch_sz: Int64,
    n_q_heads: Int64,
    n_kv_heads: Int64,
    max_seq_len: Int64,
    bytes_per_vec_k: Int64,
    bytes_per_vec_v: Int64,
    dim: Int64,
    cfg_len: Int64,
    betas_len: Int64,
) abi("C"):
    e8_decode_attn_gpu_kernel(
        q_rot, k_packed, k_rms, v_packed, v_rms, betas, cfg, attn_scale_ptr, out_rot,
        batch_sz, n_q_heads, n_kv_heads, max_seq_len,
        bytes_per_vec_k, bytes_per_vec_v, dim, cfg_len, betas_len,
    )


@export("max_e8_typecheck_op_execute")
def _max_e8_typecheck_op_execute(raw: Pointer[UInt8, MutUntrackedOrigin]) abi("C"):
    var t = _StubTensor(raw)
    var ctx = DeviceContext()
    try:
        MateE8DecodeAttnOp.execute["cpu"](t, t, t, t, t, t, t, t, t, ctx)
        MateE8DecodeAttnOp.execute["gpu"](t, t, t, t, t, t, t, t, t, ctx)
    except:
        pass


@export("max_e8_decode_block_rt")
def _max_e8_decode_block_rt_export(
    code: Int32,
    scale: Float32,
    q_mod: Int32,
    out_vals: Pointer[Float32, MutAnyOrigin],
) abi("C"):
    out_vals.unsafe_store[width=8](0, _decode_e8_block_rt(code, scale, q_mod))


@export("max_e8_decode_attn_cpu")
def _max_e8_decode_attn_cpu_export(
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    out_rot: Pointer[Float32, MutAnyOrigin],
    batch_sz: Int64,
    n_q_heads: Int64,
    n_kv_heads: Int64,
    max_seq_len: Int64,
    bytes_per_vec_k: Int64,
    bytes_per_vec_v: Int64,
    dim: Int64,
    cfg_len: Int64,
    betas_len: Int64,
) abi("C"):
    _e8_decode_attn_cpu(
        q_rot, k_packed, k_rms, v_packed, v_rms, betas, cfg, attn_scale_ptr, out_rot,
        Int(batch_sz), Int(n_q_heads), Int(n_kv_heads), Int(max_seq_len),
        Int(bytes_per_vec_k), Int(bytes_per_vec_v), Int(dim),
        Int(cfg_len), Int(betas_len),
    )
"""
    shim_src = tmp_dir / "max_e8_verify.mojo"
    shim_src.write_text(stripped, encoding="ascii")
    so_path = tmp_dir / "libmax_e8_verify.so"
    ll_path = tmp_dir / "max_e8_verify.ll"

    mojo_bin = _find_mojo_bin()
    proc = subprocess.run(
        [
            mojo_bin,
            "build",
            "--emit",
            "shared-lib",
            "-O3",
            "-I",
            str(tmp_dir),
            str(shim_src),
            "-o",
            str(so_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"max_ops/e8_ops.mojo build failed:\n{proc.stderr}"

    proc_ll = subprocess.run(
        [
            mojo_bin,
            "build",
            "--emit",
            "llvm",
            "-O3",
            "-I",
            str(tmp_dir),
            str(shim_src),
            "-o",
            str(ll_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_ll.returncode == 0, f"LLVM IR emit failed:\n{proc_ll.stderr}"
    llvm_ir = ll_path.read_text(encoding="utf-8")

    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    f32 = ctypes.c_float

    lib.max_e8_decode_block_rt.argtypes = [i32, f32, i32, vp]
    lib.max_e8_decode_block_rt.restype = None

    lib.max_e8_decode_attn_cpu.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i64, i64, i64, i64, i64, i64, i64, i64, i64,
    ]
    lib.max_e8_decode_attn_cpu.restype = None

    assert hasattr(lib, "max_e8_typecheck_gpu")
    assert hasattr(lib, "max_e8_typecheck_op_execute")
    return lib, llvm_ir


def _run_mojo_decode_attention(
    lib: ctypes.CDLL,
    cache: E8LatticeKVCache,
    q: torch.Tensor,
) -> torch.Tensor:
    """Run rotated-space Mojo E8 fused decode attention matching E8LatticeKVCache.decode_attention."""
    squeeze_b = False
    if q.ndim == 2:
        q = q.unsqueeze(0)
        squeeze_b = True

    b_sz, n_q_heads, _ = q.shape
    gqa_ratio = n_q_heads // cache.n_kv_heads
    attn_scale = 1.0 / math.sqrt(float(cache.head_dim))

    q_pad = cache._pad_last_dim(q.to(dtype=torch.float32))
    q_g = q_pad.reshape(b_sz, cache.n_kv_heads, gqa_ratio, cache.padded_dim)
    q_rot = _rotate_forward(q_g, cache.quats_k).contiguous()

    k_packed_np = cache.k_packed[:, :, : cache.seq_len, :].contiguous().numpy()
    k_rms_np = cache.k_rms[:, :, : cache.seq_len].to(torch.float32).contiguous().numpy()
    v_packed_np = cache.v_packed[:, :, : cache.seq_len, :].contiguous().numpy()
    v_rms_np = cache.v_rms[:, :, : cache.seq_len].to(torch.float32).contiguous().numpy()
    betas_np = cache.betas_t.contiguous().numpy()
    q_rot_np = q_rot.numpy()
    out_rot_np = np.empty_like(q_rot_np)

    q_mod = int(cache.cfg.q)
    bits_per_block = int(cache.cfg.bits_per_block)
    seq_len = int(cache.seq_len)
    padded_dim = int(cache.padded_dim)

    for b in range(b_sz):
        for kvh in range(cache.n_kv_heads):
            kp_ptr = int(k_packed_np[b, kvh].ctypes.data)
            kr_ptr = int(k_rms_np[b, kvh].ctypes.data)
            vp_ptr = int(v_packed_np[b, kvh].ctypes.data)
            vr_ptr = int(v_rms_np[b, kvh].ctypes.data)
            betas_ptr = int(betas_np.ctypes.data)
            for g in range(gqa_ratio):
                lib.mate_e8_decode_attn_f32(
                    int(q_rot_np[b, kvh, g].ctypes.data),
                    kp_ptr,
                    kr_ptr,
                    vp_ptr,
                    vr_ptr,
                    betas_ptr,
                    int(out_rot_np[b, kvh, g].ctypes.data),
                    seq_len,
                    padded_dim,
                    q_mod,
                    bits_per_block,
                    attn_scale,
                )

    out_rot = torch.from_numpy(out_rot_np)
    out_full = _rotate_inverse(out_rot, cache.quats_v)[..., : cache.head_dim]
    out = out_full.reshape(b_sz, n_q_heads, cache.head_dim).to(dtype=q.dtype)
    return out.squeeze(0) if squeeze_b else out


def test_max_e8_ops_plain_ascii_and_contract(max_e8_lib: tuple[ctypes.CDLL, str]) -> None:
    raw = MAX_E8_MOJO_PATH.read_bytes()
    assert all(b < 128 for b in raw), "max_ops/e8_ops.mojo must be plain ASCII"
    src = raw.decode("ascii")

    assert "from max.gpu.primitives.warp import shuffle_xor" in src
    assert "E8_V_SKIP_THRESHOLD = Float32(-11.5)" in src
    assert "shuffle_xor(dot, UInt32(4))" in src
    assert "shuffle_xor(dot, UInt32(2))" in src
    assert "shuffle_xor(dot, UInt32(1))" in src

    # Verify the GPU kernel removed the inner-loop barrier (only 3 barriers remain:
    # shared_q load, shared_acc store, and group-weight reduction).
    gpu_fn_start = src.index("def e8_decode_attn_gpu_kernel(")
    gpu_fn_end = src.index("def _e8_decode_attn_cpu(")
    gpu_fn = src[gpu_fn_start:gpu_fn_end]
    assert gpu_fn.count("barrier()") == 3
    assert "shared_dots" not in gpu_fn

    # Verify exact quarter-integer coset residual path is present for non-power-of-2 q=6/12
    # (exact half-integer diffs and quarter-integer squared norms eliminate GPU tie drift).
    assert "round(w / q_v)" in src
    assert "round(ws / q_v)" in src
    _, llvm_ir = max_e8_lib
    fn_start = llvm_ir.index("@max_e8_decode_block_rt(")
    fn_end = llvm_ir.index("\n}\n", fn_start)
    fn_ir = llvm_ir[fn_start:fn_end]
    assert fn_ir.count("fmul float ") >= 16
    assert fn_ir.count("fadd float ") >= 14


@pytest.mark.parametrize("q_cfg", [_E8_Q4_BPB16, E8_RATE_CONFIGS["3.0"], E8_RATE_CONFIGS["3.375"], E8_RATE_CONFIGS["4.0"]])
def test_max_e8_decode_block_rt_parity_all_q(
    max_e8_lib: tuple[ctypes.CDLL, str],
    q_cfg: E8RateConfig,
) -> None:
    lib, _ = max_e8_lib
    q = q_cfg.q
    betas_t = torch.tensor(q_cfg.betas, dtype=torch.float32)

    rng = np.random.default_rng(200 + q)
    max_code = q**8
    rand_codes = rng.integers(0, max_code, size=2048, dtype=np.int64)

    half_q = q // 2
    boundary_digits = [
        [0] * 8,
        [q - 1] * 8,
        [half_q] * 8,
        [0, half_q, 0, half_q, 0, half_q, 0, 1],
        [half_q, 0, half_q, 0, half_q, 0, half_q, q - 1],
        [1, 2, 3, 0, 1, 2, 3, 1],
    ]
    boundary_codes = []
    for digs in boundary_digits:
        c = 0
        mult = 1
        for d in digs:
            c += (d % q) * mult
            mult *= q
        boundary_codes.append(c)

    all_codes = np.concatenate([np.array(boundary_codes, dtype=np.int64), rand_codes])
    beta_idx = rng.integers(0, len(q_cfg.betas), size=len(all_codes), dtype=np.int64)
    rms_vals = rng.uniform(0.2, 5.0, size=len(all_codes)).astype(np.float32)

    codes_t = torch.from_numpy(all_codes.astype(np.int32))
    beta_idx_t = torch.from_numpy(beta_idx.astype(np.uint8))
    ref = _decode_e8_blocks(codes_t, beta_idx_t, q_cfg, _E8_G_CPU, betas_t)
    ref = ref * torch.from_numpy(rms_vals).unsqueeze(-1)

    got = np.empty((len(all_codes), 8), dtype=np.float32)
    for i in range(len(all_codes)):
        scale = float(q_cfg.betas[int(beta_idx[i])]) * float(rms_vals[i])
        lib.max_e8_decode_block_rt(
            int(all_codes[i]),
            scale,
            int(q),
            int(got[i].ctypes.data),
        )

    max_diff = float(np.max(np.abs(got - ref.numpy())))
    assert max_diff < 1e-5, f"max_ops _decode_e8_block_rt q={q}: max_diff={max_diff:.3e}"


@pytest.mark.parametrize(
    "q_cfg",
    [
        _E8_Q4_BPB16,
        _E8_Q4_BPB19,
        E8_RATE_CONFIGS["3.0"],
        E8_RATE_CONFIGS["3.375"],
        E8_RATE_CONFIGS["4.0"],
    ],
)
def test_max_e8_decode_attn_cpu_parity_all_q(
    max_e8_lib: tuple[ctypes.CDLL, str],
    q_cfg: E8RateConfig,
) -> None:
    lib, _ = max_e8_lib
    torch.manual_seed(500 + q_cfg.q * 13 + q_cfg.bits_per_block)

    batch_sz = 2
    n_kv_heads = 2
    n_q_heads = 8
    gqa_ratio = n_q_heads // n_kv_heads
    dim = 128
    n_blocks = dim // 8
    seq_len = 64
    max_seq_len = 80
    attn_scale = 1.0 / math.sqrt(float(dim))

    betas_t = torch.tensor(q_cfg.betas, dtype=torch.float32)
    q_rot = torch.randn((batch_sz, n_q_heads, dim), dtype=torch.float32).contiguous()

    k_raw = torch.randn((batch_sz, n_kv_heads, seq_len, dim), dtype=torch.float32)
    v_raw = torch.randn((batch_sz, n_kv_heads, seq_len, dim), dtype=torch.float32)
    k_rms_act = torch.sqrt((k_raw * k_raw).mean(dim=-1).clamp_min(1e-12))
    v_rms_act = torch.sqrt((v_raw * v_raw).mean(dim=-1).clamp_min(1e-12))

    k_codes, k_bi = _encode_e8_blocks(
        (k_raw / k_rms_act.unsqueeze(-1)).reshape(batch_sz, n_kv_heads, seq_len, n_blocks, 8),
        q_cfg,
        _E8_G_CPU,
        _E8_G_INV_CPU,
        betas_t,
    )
    v_codes, v_bi = _encode_e8_blocks(
        (v_raw / v_rms_act.unsqueeze(-1)).reshape(batch_sz, n_kv_heads, seq_len, n_blocks, 8),
        q_cfg,
        _E8_G_CPU,
        _E8_G_INV_CPU,
        betas_t,
    )
    if q_cfg.bits_per_block == 16:
        k_bi = torch.zeros_like(k_bi)
        v_bi = torch.zeros_like(v_bi)

    kp_act = _pack_e8_any(k_codes, k_bi, q_cfg)
    vp_act = _pack_e8_any(v_codes, v_bi, q_cfg)
    bpv = kp_act.shape[-1]

    k_packed = torch.zeros((batch_sz, n_kv_heads, max_seq_len, bpv), dtype=torch.uint8)
    v_packed = torch.zeros((batch_sz, n_kv_heads, max_seq_len, bpv), dtype=torch.uint8)
    k_rms = torch.zeros((batch_sz, n_kv_heads, max_seq_len), dtype=torch.float32)
    v_rms = torch.zeros((batch_sz, n_kv_heads, max_seq_len), dtype=torch.float32)
    k_packed[:, :, :seq_len, :] = kp_act
    v_packed[:, :, :seq_len, :] = vp_act
    k_rms[:, :, :seq_len] = k_rms_act
    v_rms[:, :, :seq_len] = v_rms_act

    # Reference PyTorch rotated-space decode attention.
    k_dec = _decode_e8_blocks(k_codes, k_bi, q_cfg, _E8_G_CPU, betas_t).reshape(
        batch_sz, n_kv_heads, seq_len, dim
    ) * k_rms_act.unsqueeze(-1)
    v_dec = _decode_e8_blocks(v_codes, v_bi, q_cfg, _E8_G_CPU, betas_t).reshape(
        batch_sz, n_kv_heads, seq_len, dim
    ) * v_rms_act.unsqueeze(-1)
    q_g = q_rot.reshape(batch_sz, n_kv_heads, gqa_ratio, dim)
    scores = torch.einsum("bhgd,bhsd->bhgs", q_g, k_dec) * attn_scale
    probs = torch.softmax(scores, dim=-1)
    out_ref = torch.einsum("bhgs,bhsd->bhgd", probs, v_dec).reshape(batch_sz, n_q_heads, dim)

    cfg_t = torch.tensor([q_cfg.q, q_cfg.bits_per_block, seq_len, gqa_ratio], dtype=torch.int32)
    scale_t = torch.tensor([attn_scale], dtype=torch.float32)
    out_got = torch.empty_like(q_rot)

    lib.max_e8_decode_attn_cpu(
        q_rot.data_ptr(),
        k_packed.data_ptr(),
        k_rms.data_ptr(),
        v_packed.data_ptr(),
        v_rms.data_ptr(),
        betas_t.data_ptr(),
        cfg_t.data_ptr(),
        scale_t.data_ptr(),
        out_got.data_ptr(),
        batch_sz,
        n_q_heads,
        n_kv_heads,
        max_seq_len,
        bpv,
        bpv,
        dim,
        cfg_t.numel(),
        betas_t.numel(),
    )

    max_diff = float((out_got - out_ref).abs().max().item())
    assert max_diff < 1e-5, (
        f"max_ops _e8_decode_attn_cpu q={q_cfg.q} bpb={q_cfg.bits_per_block}: max_diff={max_diff:.3e}"
    )


def test_max_e8_decode_attn_asymmetric_kv_and_tail_skip(
    max_e8_lib: tuple[ctypes.CDLL, str],
) -> None:
    """Verify asymmetric K(q=8,bpb=27)/V(q=4,bpb=19) and softmax-tail V-decode skip."""
    lib, _ = max_e8_lib
    torch.manual_seed(777)

    k_cfg = E8_RATE_CONFIGS["3.375"]
    v_cfg = _E8_Q4_BPB19
    betas_k = torch.tensor(k_cfg.betas, dtype=torch.float32)
    betas_v = torch.tensor(v_cfg.betas, dtype=torch.float32)
    betas_both = torch.cat([betas_k, betas_v], dim=0).contiguous()

    batch_sz = 1
    n_kv_heads = 2
    n_q_heads = 4
    gqa_ratio = 2
    dim = 128
    n_blocks = dim // 8
    seq_len = 96
    attn_scale = 1.0 / math.sqrt(float(dim))

    k_raw = torch.randn((batch_sz, n_kv_heads, seq_len, dim), dtype=torch.float32)
    v_raw = torch.randn((batch_sz, n_kv_heads, seq_len, dim), dtype=torch.float32)
    q_rot = torch.randn((batch_sz, n_q_heads, dim), dtype=torch.float32).contiguous()

    # Plant an early strong needle at position 3 so >80% of later tokens trigger
    # softmax-tail V-decode skip (score - m_max < -11.5).
    for kvh in range(n_kv_heads):
        needle = q_rot[0, kvh * gqa_ratio]
        k_raw[0, kvh, 3] = needle * 2.2
        v_raw[0, kvh, 3] = torch.randn((dim,), dtype=torch.float32) * 2.0

    k_rms = torch.sqrt((k_raw * k_raw).mean(dim=-1).clamp_min(1e-12)).contiguous()
    v_rms = torch.sqrt((v_raw * v_raw).mean(dim=-1).clamp_min(1e-12)).contiguous()

    k_codes, k_bi = _encode_e8_blocks(
        (k_raw / k_rms.unsqueeze(-1)).reshape(batch_sz, n_kv_heads, seq_len, n_blocks, 8),
        k_cfg,
        _E8_G_CPU,
        _E8_G_INV_CPU,
        betas_k,
    )
    v_codes, v_bi = _encode_e8_blocks(
        (v_raw / v_rms.unsqueeze(-1)).reshape(batch_sz, n_kv_heads, seq_len, n_blocks, 8),
        v_cfg,
        _E8_G_CPU,
        _E8_G_INV_CPU,
        betas_v,
    )
    k_packed = _pack_e8_any(k_codes, k_bi, k_cfg).contiguous()
    v_packed = _pack_e8_any(v_codes, v_bi, v_cfg).contiguous()
    assert k_packed.shape[-1] != v_packed.shape[-1]

    k_dec = _decode_e8_blocks(k_codes, k_bi, k_cfg, _E8_G_CPU, betas_k).reshape(
        batch_sz, n_kv_heads, seq_len, dim
    ) * k_rms.unsqueeze(-1)
    v_dec = _decode_e8_blocks(v_codes, v_bi, v_cfg, _E8_G_CPU, betas_v).reshape(
        batch_sz, n_kv_heads, seq_len, dim
    ) * v_rms.unsqueeze(-1)
    q_g = q_rot.reshape(batch_sz, n_kv_heads, gqa_ratio, dim)
    scores = torch.einsum("bhgd,bhsd->bhgs", q_g, k_dec) * attn_scale
    # Confirm a large fraction of tokens fall below the -11.5 tail threshold for the needle head.
    needle_scores = scores[0, 0, 0]
    tail_frac = float((needle_scores - needle_scores.max() < -11.5).float().mean().item())
    assert tail_frac > 0.70, f"expected >70% tail-skipped tokens, got {tail_frac:.2%}"

    probs = torch.softmax(scores, dim=-1)
    out_ref = torch.einsum("bhgs,bhsd->bhgd", probs, v_dec).reshape(batch_sz, n_q_heads, dim)

    cfg_t = torch.tensor(
        [k_cfg.q, k_cfg.bits_per_block, seq_len, gqa_ratio, v_cfg.q, v_cfg.bits_per_block],
        dtype=torch.int32,
    )
    scale_t = torch.tensor([attn_scale], dtype=torch.float32)
    out_got = torch.empty_like(q_rot)

    lib.max_e8_decode_attn_cpu(
        q_rot.data_ptr(),
        k_packed.data_ptr(),
        k_rms.data_ptr(),
        v_packed.data_ptr(),
        v_rms.data_ptr(),
        betas_both.data_ptr(),
        cfg_t.data_ptr(),
        scale_t.data_ptr(),
        out_got.data_ptr(),
        batch_sz,
        n_q_heads,
        n_kv_heads,
        seq_len,
        k_packed.shape[-1],
        v_packed.shape[-1],
        dim,
        cfg_t.numel(),
        betas_both.numel(),
    )

    max_diff = float((out_got - out_ref).abs().max().item())
    assert max_diff < 1e-5, f"asymmetric K8/V4 + tail skip max_diff={max_diff:.3e}"


@pytest.mark.parametrize("rate", ["3.0", "3.375", "4.0"])
def test_e8_decode_block_exact_parity(e8_lib: ctypes.CDLL, rate: str) -> None:
    cfg = E8_RATE_CONFIGS[rate]
    q = cfg.q
    betas_t = torch.tensor(cfg.betas, dtype=torch.float32)

    rng = np.random.default_rng(100 + q)
    max_code = q**8
    rand_codes = rng.integers(0, max_code, size=1024, dtype=np.int64)

    # Include boundary codes where w / q hits exact half-integers (0.5, 1.5, ...).
    half_q = q // 2
    boundary_digits = [
        [0] * 8,
        [q - 1] * 8,
        [half_q] * 8,
        [0, half_q, 0, half_q, 0, half_q, 0, 1],
        [half_q, 0, half_q, 0, half_q, 0, half_q, q - 1],
        [1, 2, 3, 4, 5, 0, 1, 2],
    ]
    boundary_codes = []
    for digs in boundary_digits:
        c = 0
        mult = 1
        for d in digs:
            c += (d % q) * mult
            mult *= q
        boundary_codes.append(c)

    all_codes = np.concatenate([np.array(boundary_codes, dtype=np.int64), rand_codes])
    beta_idx = rng.integers(0, len(cfg.betas), size=len(all_codes), dtype=np.int64)
    rms_vals = rng.uniform(0.2, 5.0, size=len(all_codes)).astype(np.float32)

    codes_t = torch.from_numpy(all_codes.astype(np.int32))
    beta_idx_t = torch.from_numpy(beta_idx.astype(np.uint8))
    ref = _decode_e8_blocks(codes_t, beta_idx_t, cfg, _E8_G_CPU, betas_t)
    ref = ref * torch.from_numpy(rms_vals).unsqueeze(-1)

    got = np.empty((len(all_codes), 8), dtype=np.float32)
    for i in range(len(all_codes)):
        e8_lib.mate_e8_decode_block_f32(
            int(all_codes[i]),
            float(cfg.betas[int(beta_idx[i])]),
            float(rms_vals[i]),
            int(q),
            int(got[i].ctypes.data),
        )

    max_diff = float(np.max(np.abs(got - ref.numpy())))
    assert max_diff < 1e-5, f"rate={rate}: block decode max_diff={max_diff:.3e}"


@pytest.mark.parametrize("rate", ["3.0", "3.375", "4.0"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("seq_len", [64, 512])
def test_e8_mojo_decode_attn_parity(
    e8_lib: ctypes.CDLL,
    rate: str,
    head_dim: int,
    seq_len: int,
) -> None:
    torch.manual_seed(hash((rate, head_dim, seq_len)) & 0xFFFFFFFF)
    n_kv_heads = 2
    n_q_heads = 8

    k = torch.randn(seq_len, n_kv_heads, head_dim, dtype=torch.float32)
    v = torch.randn(seq_len, n_kv_heads, head_dim, dtype=torch.float32)
    # Inject strong RoPE-like persistent channel outliers into K.
    k[:, :, :4] = k[:, :, :4] * 12.0 + 5.0
    k[:, :, head_dim // 2 : head_dim // 2 + 4] = (
        k[:, :, head_dim // 2 : head_dim // 2 + 4] * 8.0 - 3.5
    )
    q = torch.randn(n_q_heads, head_dim, dtype=torch.float32)

    cache = E8LatticeKVCache(
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=seq_len + 16,
        rate=rate,
        seed=17,
    )
    cache.append(k, v)

    out_ref = cache.decode_attention(q, use_native=False)
    out_mojo = _run_mojo_decode_attention(e8_lib, cache, q)

    max_diff = float((out_mojo - out_ref).abs().max().item())
    assert max_diff < 1e-4, (
        f"rate={rate} head_dim={head_dim} seq_len={seq_len}: max_diff={max_diff:.3e}"
    )
    assert torch.allclose(out_mojo, out_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("rate", ["3.0", "3.375", "4.0"])
def test_e8_mojo_decode_attn_edge_cases(e8_lib: ctypes.CDLL, rate: str) -> None:
    for head_dim, seq_len in [(96, 1), (96, 7), (64, 17)]:
        torch.manual_seed(head_dim * 31 + seq_len)
        cache = E8LatticeKVCache(
            n_kv_heads=2,
            head_dim=head_dim,
            max_seq_len=32,
            batch_size=2,
            rate=rate,
            seed=9,
        )
        k = torch.randn(2, seq_len, 2, head_dim)
        v = torch.randn(2, seq_len, 2, head_dim)
        k[:, :, :, :4] = k[:, :, :, :4] * 10.0 + 4.0
        cache.append(k, v)
        q = torch.randn(2, 4, head_dim)

        out_ref = cache.decode_attention(q, use_native=False)
        out_mojo = _run_mojo_decode_attention(e8_lib, cache, q)
        max_diff = float((out_mojo - out_ref).abs().max().item())
        assert max_diff < 1e-4, (
            f"rate={rate} head_dim={head_dim} seq_len={seq_len}: max_diff={max_diff:.3e}"
        )


def test_e8_mojo_cpu_speedup_seq2048(e8_lib: ctypes.CDLL) -> None:
    torch.manual_seed(42)
    seq_len = 2048
    n_kv_heads = 1
    n_q_heads = 1
    head_dim = 128

    k = torch.randn(seq_len, n_kv_heads, head_dim, dtype=torch.float32)
    v = torch.randn(seq_len, n_kv_heads, head_dim, dtype=torch.float32)
    k[:, :, :4] = k[:, :, :4] * 10.0 + 4.0
    q = torch.randn(n_q_heads, head_dim, dtype=torch.float32)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        print("\n--- E8 KV Decode Attention CPU Speedup (seq_len=2048, H_q=1, H_kv=1, D=128) ---")
        for rate in ("3.0", "3.375", "4.0"):
            cache = E8LatticeKVCache(
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                max_seq_len=seq_len,
                rate=rate,
                seed=23,
            )
            cache.append(k, v)

            # Warmup and parity check.
            out_ref = cache.decode_attention(q, use_native=False)
            out_mojo = _run_mojo_decode_attention(e8_lib, cache, q)
            max_diff = float((out_mojo - out_ref).abs().max().item())
            assert max_diff < 1e-4, f"rate={rate}: seq=2048 max_diff={max_diff:.3e}"

            n_iters_pt = 5
            t0 = time.perf_counter()
            for _ in range(n_iters_pt):
                _ = cache.decode_attention(q, use_native=False)
            pt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters_pt

            # Pre-slice contiguous buffers once (steady-state decode step).
            k_packed_np = cache.k_packed[:, :, :seq_len, :].contiguous().numpy()
            k_rms_np = cache.k_rms[:, :, :seq_len].to(torch.float32).contiguous().numpy()
            v_packed_np = cache.v_packed[:, :, :seq_len, :].contiguous().numpy()
            v_rms_np = cache.v_rms[:, :, :seq_len].to(torch.float32).contiguous().numpy()
            betas_np = cache.betas_t.contiguous().numpy()
            q_g = q.unsqueeze(0).reshape(1, n_kv_heads, 1, head_dim)
            q_rot_np = _rotate_forward(q_g, cache.quats_k).contiguous().numpy()
            out_rot_np = np.empty_like(q_rot_np)
            attn_scale = 1.0 / math.sqrt(float(head_dim))
            q_mod = int(cache.cfg.q)
            bits_per_block = int(cache.cfg.bits_per_block)

            kp_ptr = int(k_packed_np[0, 0].ctypes.data)
            kr_ptr = int(k_rms_np[0, 0].ctypes.data)
            vp_ptr = int(v_packed_np[0, 0].ctypes.data)
            vr_ptr = int(v_rms_np[0, 0].ctypes.data)
            betas_ptr = int(betas_np.ctypes.data)
            q_ptr = int(q_rot_np[0, 0, 0].ctypes.data)
            out_ptr = int(out_rot_np[0, 0, 0].ctypes.data)

            n_iters_mojo = 30
            t1 = time.perf_counter()
            for _ in range(n_iters_mojo):
                e8_lib.mate_e8_decode_attn_f32(
                    q_ptr,
                    kp_ptr,
                    kr_ptr,
                    vp_ptr,
                    vr_ptr,
                    betas_ptr,
                    out_ptr,
                    seq_len,
                    head_dim,
                    q_mod,
                    bits_per_block,
                    attn_scale,
                )
            mojo_ms = (time.perf_counter() - t1) * 1000.0 / n_iters_mojo
            speedup = pt_ms / mojo_ms
            print(
                f"rate={rate:>5s} | PyTorch={pt_ms:7.2f} ms | Mojo={mojo_ms:6.2f} ms | "
                f"speedup={speedup:6.1f}x | max_diff={max_diff:.2e}"
            )
            assert speedup > 10.0, (
                f"rate={rate}: expected >10x CPU speedup, got {speedup:.2f}x "
                f"(PyTorch={pt_ms:.2f}ms, Mojo={mojo_ms:.2f}ms)"
            )
    finally:
        torch.set_num_threads(prev_threads)
