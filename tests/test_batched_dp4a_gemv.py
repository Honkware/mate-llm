"""Unit tests for batched M=2..16 IMMA / DP4A INT8 GEMV kernel and dispatch routing."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mate import cuda_ext
from mate.cptc import IH4_DP4A_MULT
from mate.cuda_ext import _ops_gemv
from mate.cuda_ext._build import verify_cuda_source_syntax
from mate.linear import TrellisLinear


def _make_stub_trellis_linear(
    *,
    out_features: int = 256,
    padded_in: int = 256,
    bits: int = 3,
    trellis_depth: int = 10,
    subspace_dim: int = 128,
    poly_alu: bool = True,
    with_svh: bool = False,
    with_bias: bool = False,
) -> TrellisLinear:
    """Construct a lightweight TrellisLinear without running trellis encoding."""
    mod = TrellisLinear.__new__(TrellisLinear)
    torch.nn.Module.__init__(mod)
    mod.in_features = padded_in
    mod.out_features = out_features
    mod.padded_in = padded_in
    mod.bits = bits
    mod.trellis_depth = trellis_depth
    mod.subspace_dim = subspace_dim
    mod.a0 = IH4_DP4A_MULT & 0xFFFF if poly_alu else 0x1234
    mod.a1 = (IH4_DP4A_MULT >> 16) & 0xFFFF if poly_alu else 0x5678
    mod._is_poly_alu = poly_alu
    mod.input_already_rotated = False

    n_groups = padded_in // subspace_dim
    tile_rows = 256 // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    bytes_per_tile = (256 * bits) // 8
    mod.register_buffer(
        "packed", torch.zeros((total_blocks, n_groups, bytes_per_tile), dtype=torch.uint8)
    )
    mod.register_buffer(
        "tile_scales", torch.ones((total_blocks, n_groups), dtype=torch.float16)
    )
    mod.register_buffer("lut_f32", torch.linspace(-1.0, 1.0, 256, dtype=torch.float32))
    mod.register_buffer("svh", torch.full((out_features,), 2.0) if with_svh else None)
    mod.bias = (
        torch.nn.Parameter(torch.full((out_features,), 0.5), requires_grad=False)
        if with_bias
        else None
    )
    return mod


def test_cuda_source_syntax_and_batched_symbols():
    """Verify CUDA source syntax and presence of batched DP4A / M=1..16 IMMA symbols."""
    verify_cuda_source_syntax()
    csrc_dir = Path(__file__).resolve().parents[1] / "mate" / "csrc"
    v3_text = (csrc_dir / "mate_gemv_v3.cuh").read_text(encoding="ascii")
    assert "trellis_gemv_v3_i8_b3_alu_batched_kernel" in v3_text
    assert "trellis_gemv_v3_i8_b4_alu_batched_kernel" in v3_text
    assert "trellis_gemv_v3_i8_b3_alu_streamk_batched_kernel" in v3_text
    assert "trellis_gemv_v3_i8_b4_alu_streamk_batched_kernel" in v3_text
    assert "v3_get_streamk_batched_workspace" in v3_text
    assert "v3_prefer_b3_alu_streamk_batched_carveout_once" in v3_text
    assert "v3_prefer_b4_alu_streamk_batched_carveout_once" in v3_text
    assert "v3_batched_streamk_requested" in v3_text
    assert "MATE_BATCHED_KERNEL" in v3_text
    assert "mate_cuda_trellis_gemv_v3_i8_batched_preq" in v3_text
    assert "dispatch_trellis_gemv_v3_i8_batched" in v3_text

    # Stream-K batched kernels must remain zero-SMEM and zero-__syncthreads.
    sk_b3_start = v3_text.index("trellis_gemv_v3_i8_b3_alu_streamk_batched_kernel(")
    sk_b3_end = v3_text.index("trellis_gemv_v3_i8_b4_lut1k_kernel(")
    sk_b3_body = v3_text[sk_b3_start:sk_b3_end]
    assert "__syncthreads" not in sk_b3_body
    assert "__shared__" not in sk_b3_body
    assert "v3_ldg_weight_na_u4(ptr0 + lane)" in sk_b3_body

    sk_b4_start = v3_text.index("trellis_gemv_v3_i8_b4_alu_streamk_batched_kernel(")
    sk_b4_body = v3_text[sk_b4_start:sk_b3_start]
    assert "__syncthreads" not in sk_b4_body
    assert "__shared__" not in sk_b4_body

    t2tc_text = (csrc_dir / "mate_t2tc.cu").read_text(encoding="ascii")
    assert "mate_cuda_trellis_gemv_v3_i8_batched_preq" in t2tc_text

    imma_text = (csrc_dir / "mate_imma_m8.cuh").read_text(encoding="ascii")
    assert "imma_prefer_l1_carveout_once" in imma_text
    assert "imma_pairlut_prefer_smem_once" in imma_text
    assert "imma_coal_prefer_smem_once" in imma_text
    assert "trellis_ih4_imma_b3_s64_pairlut_kernel" in imma_text
    assert "trellis_ih4_imma_b3_s64_coal_kernel" in imma_text
    assert "imma_xsum_from_xbias" in imma_text
    assert "sh_pair_lut[8192]" in imma_text
    assert "cudaFuncAttributePreferredSharedMemoryCarveout" in imma_text
    assert "MATE_IMMA_PAIRLUT" in imma_text
    assert "MATE_IMMA_COAL" in imma_text
    assert "int N_TILES = 1" in imma_text
    assert "1 <= M <= 16" in imma_text
    assert "sh_x_u4" not in imma_text
    assert "sh_xsum" not in imma_text
    assert "sh_xsc" not in imma_text

    # The general zero-SMEM kernel must remain barrier- and SMEM-free.
    m8_start = imma_text.index("trellis_ih4_imma_m8_kernel(")
    m8_end = imma_text.index("imma_compute_group_step_b3_s64_pairlut(")
    m8_body = imma_text[m8_start:m8_end]
    assert "__syncthreads" not in m8_body
    assert "__syncwarp" not in m8_body
    assert "sh_w[" not in m8_body

    # The Round-8 coalesced kernel must have zero Pair-LUT and zero __syncthreads.
    coal_start = imma_text.index("trellis_ih4_imma_b3_s64_coal_kernel(")
    coal_end = imma_text.index("imma_prefer_l1_carveout_once(")
    coal_body = imma_text[coal_start:coal_end]
    assert "sh_pair_lut" not in coal_body
    assert "__syncthreads" not in coal_body
    assert "sh_w[IMMA_M8_WARPS_PER_BLOCK][4][100]" in coal_body

    # Round-10/11 Stream-K coalesced IMMA kernels (b3_s64, b4_s64, s128) and persistent workspace.
    assert "trellis_ih4_imma_streamk_b3_s64_kernel" in imma_text
    assert "trellis_ih4_imma_streamk_b4_s64_kernel" in imma_text
    assert "trellis_ih4_imma_streamk_s128_kernel" in imma_text
    assert "ImmaStreamKWorkspace" in imma_text
    assert "imma_get_streamk_workspace" in imma_text
    assert "imma_streamk_prefer_l1_carveout_once" in imma_text
    assert "imma_streamk_b4_s64_prefer_l1_carveout_once" in imma_text
    assert "imma_streamk_s128_prefer_smem_once" in imma_text
    assert "imma_streamk_enabled" in imma_text
    assert "dispatch_imma_streamk_b3_s64" in imma_text
    assert "dispatch_imma_streamk_b4_s64" in imma_text
    assert "dispatch_imma_streamk_s128" in imma_text
    assert "MATE_IMMA_STREAMK" in imma_text

    sk_imma_start = imma_text.index("trellis_ih4_imma_streamk_b3_s64_kernel(")
    sk_imma_end = imma_text.index("imma_streamk_prefer_l1_carveout_once(")
    sk_imma_body = imma_text[sk_imma_start:sk_imma_end]
    assert "uint4 w[2][4][30];" in sk_imma_body
    assert "float red[4][M_CAP][17];" in sk_imma_body
    assert "const int r_loc = e & 15;" in sk_imma_body
    assert "const int m_loc = e >> 4;" in sk_imma_body
    assert "e >> M_SHIFT" not in sk_imma_body
    assert "v3_ldg_weight_na_u4(ptr_w + lane)" in sk_imma_body
    assert "v3_ldg_weight_na_u4(ptr_w + 24 + lane)" in sk_imma_body
    assert "imma_compute_group_step<" in sk_imma_body
    assert "atomicExch(&streamk_count[q_idx], 0)" in sk_imma_body
    assert "atomicExch(quad_slot + e, 0.0f)" in sk_imma_body

    sk_b4_start = imma_text.index("trellis_ih4_imma_streamk_b4_s64_kernel(")
    sk_b4_end = imma_text.index("imma_streamk_b4_s64_prefer_l1_carveout_once(")
    sk_b4_body = imma_text[sk_b4_start:sk_b4_end]
    assert "uint4 w[2][4][34];" in sk_b4_body
    assert "float red[4][M_CAP][17];" in sk_b4_body
    assert "const int r_loc = e & 15;" in sk_b4_body
    assert "const int m_loc = e >> 4;" in sk_b4_body
    assert "v3_ldg_weight_na_u4(ptr_w + 32 + lane)" in sk_b4_body
    assert "imma_compute_group_step<" in sk_b4_body

    sk_s128_start = imma_text.index("trellis_ih4_imma_streamk_s128_kernel(")
    sk_s128_end = imma_text.index("imma_streamk_s128_prefer_smem_once(")
    sk_s128_body = imma_text[sk_s128_start:sk_s128_end]
    assert "uint4 w[2][8][SMEM_STRIDE];" in sk_s128_body
    assert "float red[4][M_CAP][17];" in sk_s128_body
    assert "const int r_loc = e & 15;" in sk_s128_body
    assert "const int m_loc = e >> 4;" in sk_s128_body
    assert "imma_compute_group_step<" in sk_s128_body


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize(
    ("m_rows", "expected_route"),
    [
        (1, "preq_m1"),
        (2, "batched"),
        (3, "batched"),
        (4, "batched"),
        (5, "batched"),
        (8, "batched"),
        (16, "t2tc"),
    ],
)
def test_forward_from_rotated_i8_routing(
    monkeypatch, bits: int, subspace_dim: int, m_rows: int, expected_route: str
):
    """M=1 -> preq, M=2..8 -> batched DP4A/IMMA, M=16 -> T2TC or batched if linear.py widened."""
    mod = _make_stub_trellis_linear(
        out_features=256,
        padded_in=256,
        bits=bits,
        trellis_depth=10,
        subspace_dim=subspace_dim,
        poly_alu=True,
        with_svh=True,
        with_bias=True,
    )
    calls: list[str] = []

    def fake_preq(x_i8, *args, **kwargs):
        calls.append("preq_m1")
        return torch.ones((1, mod.out_features), dtype=kwargs["out_dtype"])

    def fake_batched(x_i8, *args, **kwargs):
        calls.append("batched")
        assert kwargs.get("svh") is mod.svh
        return torch.ones((x_i8.shape[0], mod.out_features), dtype=kwargs["out_dtype"])

    def fake_t2tc(x2d, *args, **kwargs):
        calls.append("t2tc")
        return torch.ones((x2d.shape[0], mod.out_features), dtype=kwargs["out_dtype"])

    monkeypatch.delenv("MATE_FORCE_T2TC", raising=False)
    monkeypatch.setattr(cuda_ext, "trellis_gemv_v3_i8_preq", fake_preq)
    monkeypatch.setattr(_ops_gemv, "has_trellis_gemv_v3_i8_batched_preq", lambda: True)
    monkeypatch.setattr(_ops_gemv, "trellis_gemv_v3_i8_batched_preq", fake_batched)
    if hasattr(cuda_ext, "has_trellis_gemv_v3_i8_batched_preq"):
        monkeypatch.setattr(cuda_ext, "has_trellis_gemv_v3_i8_batched_preq", lambda: True)
    if hasattr(cuda_ext, "trellis_gemv_v3_i8_batched_preq"):
        monkeypatch.setattr(cuda_ext, "trellis_gemv_v3_i8_batched_preq", fake_batched)
    monkeypatch.setattr(_ops_gemv, "trellis_gemm_t2tc", fake_t2tc)
    if hasattr(cuda_ext, "trellis_gemm_t2tc"):
        monkeypatch.setattr(cuda_ext, "trellis_gemm_t2tc", fake_t2tc)

    n_groups = mod.padded_in // subspace_dim
    x_i8 = torch.zeros((1, m_rows, mod.padded_in), dtype=torch.int8)
    x_scales = torch.ones((1, m_rows, n_groups), dtype=torch.float32)

    out = mod.forward_from_rotated_i8(x_i8, x_scales, out_dtype=torch.bfloat16)
    allowed_routes = {"batched", "t2tc"} if m_rows == 16 else {expected_route}
    assert len(calls) == 1 and calls[0] in allowed_routes
    assert out.shape == (1, m_rows, mod.out_features)
    assert out.dtype == torch.bfloat16
    expected_val = 2.5 if calls[0] == "t2tc" else 1.5
    assert torch.allclose(out.float(), torch.full_like(out.float(), expected_val))


def test_force_t2tc_and_non_alu_fallback(monkeypatch):
    """MATE_FORCE_T2TC=1, non-poly-ALU, 2-bit, and 3-bit L<10 must route to T2TC."""
    calls: list[str] = []

    def fake_batched(x_i8, *args, **kwargs):
        calls.append("batched")
        return torch.zeros((x_i8.shape[0], 256), dtype=kwargs["out_dtype"])

    def fake_t2tc(x2d, *args, **kwargs):
        calls.append("t2tc")
        return torch.zeros((x2d.shape[0], 256), dtype=kwargs["out_dtype"])

    monkeypatch.setattr(_ops_gemv, "has_trellis_gemv_v3_i8_batched_preq", lambda: True)
    monkeypatch.setattr(_ops_gemv, "trellis_gemv_v3_i8_batched_preq", fake_batched)
    monkeypatch.setattr(_ops_gemv, "trellis_gemm_t2tc", fake_t2tc)
    if hasattr(cuda_ext, "trellis_gemm_t2tc"):
        monkeypatch.setattr(cuda_ext, "trellis_gemm_t2tc", fake_t2tc)

    x_i8 = torch.zeros((4, 256), dtype=torch.int8)
    x_scales = torch.ones((4, 2), dtype=torch.float32)

    # 1. MATE_FORCE_T2TC=1 overrides batched DP4A
    mod_3b = _make_stub_trellis_linear(bits=3, trellis_depth=10, poly_alu=True)
    monkeypatch.setenv("MATE_FORCE_T2TC", "1")
    mod_3b.forward_from_rotated_i8(x_i8, x_scales, out_dtype=torch.float16)
    assert calls == ["t2tc"]
    calls.clear()
    monkeypatch.delenv("MATE_FORCE_T2TC", raising=False)

    # 2. Non-poly-ALU falls back to T2TC
    mod_non_alu = _make_stub_trellis_linear(bits=4, trellis_depth=10, poly_alu=False)
    mod_non_alu.forward_from_rotated_i8(x_i8, x_scales, out_dtype=torch.float16)
    assert calls == ["t2tc"]
    calls.clear()

    # 3. 2-bit falls back to T2TC
    mod_2b = _make_stub_trellis_linear(bits=2, trellis_depth=10, poly_alu=True)
    mod_2b.forward_from_rotated_i8(x_i8, x_scales, out_dtype=torch.float16)
    assert calls == ["t2tc"]
    calls.clear()

    # 4. 3-bit L=8 falls back to T2TC, whereas 4-bit L=8 uses batched DP4A
    mod_3b_l8 = _make_stub_trellis_linear(bits=3, trellis_depth=8, poly_alu=True)
    mod_3b_l8.forward_from_rotated_i8(x_i8, x_scales, out_dtype=torch.float16)
    assert calls == ["t2tc"]
    calls.clear()

    mod_4b_l8 = _make_stub_trellis_linear(bits=4, trellis_depth=8, poly_alu=True)
    mod_4b_l8.forward_from_rotated_i8(x_i8, x_scales, out_dtype=torch.float16)
    assert calls == ["batched"]


def test_cuda_unavailable_fallback(monkeypatch):
    """When CUDA extension is unavailable, has_trellis_gemv_v3_i8_batched_preq() returns False."""
    def fail_ext():
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(_ops_gemv, "get_cuda_ext", fail_ext)
    assert _ops_gemv.has_trellis_gemv_v3_i8_batched_preq() is False

    calls: list[str] = []

    def fake_t2tc(x2d, *args, **kwargs):
        calls.append("t2tc")
        return torch.zeros((x2d.shape[0], 256), dtype=kwargs["out_dtype"])

    monkeypatch.setattr(_ops_gemv, "trellis_gemm_t2tc", fake_t2tc)
    if hasattr(cuda_ext, "trellis_gemm_t2tc"):
        monkeypatch.setattr(cuda_ext, "trellis_gemm_t2tc", fake_t2tc)

    mod = _make_stub_trellis_linear(bits=3, trellis_depth=10, poly_alu=True)
    x_i8 = torch.zeros((4, 256), dtype=torch.int8)
    x_scales = torch.ones((4, 2), dtype=torch.float32)
    out = mod.forward_from_rotated_i8(x_i8, x_scales, out_dtype=torch.bfloat16)
    assert calls == ["t2tc"]
    assert out.shape == (4, 256)


def test_batched_preq_wrapper_shapes(monkeypatch):
    """trellis_gemv_v3_i8_batched_preq reshapes 3D inputs/x_bias and preserves output shape."""
    seen: dict[str, tuple[int, ...]] = {}

    def fake_cpp_preq(
        x_2d, sc_2d, packed, tile_scales, lut_f32,
        out_features, padded_in, bits, trellis_depth, a0, a1, subspace_dim,
        code, res_2d, xb_2d, svh,
    ):
        seen["x_2d"] = tuple(x_2d.shape)
        seen["sc_2d"] = tuple(sc_2d.shape)
        seen["xb_2d"] = tuple(xb_2d.shape) if xb_2d is not None else ()
        return torch.zeros((x_2d.shape[0], out_features), dtype=torch.bfloat16)

    fake_ext = SimpleNamespace(mate_cuda_trellis_gemv_v3_i8_preq=fake_cpp_preq)
    monkeypatch.setattr(_ops_gemv, "get_cuda_ext", lambda: fake_ext)

    assert _ops_gemv.has_trellis_gemv_v3_i8_batched_preq() is True
    x_i8 = torch.zeros((2, 3, 256), dtype=torch.int8)
    x_sc = torch.ones((2, 3, 2), dtype=torch.float32)
    x_bias = torch.zeros((2, 3, 4), dtype=torch.int32)
    y = _ops_gemv.trellis_gemv_v3_i8_batched_preq(
        x_i8, x_sc, torch.empty(0), torch.empty(0), torch.empty(0),
        out_features=128, padded_in=256, bits=3, trellis_depth=10,
        a0=0x67B1, a1=0x1656, subspace_dim=128, out_dtype=torch.bfloat16,
        x_bias=x_bias,
    )
    assert seen["x_2d"] == (6, 256)
    assert seen["sc_2d"] == (6, 2)
    assert seen["xb_2d"] == (6, 4)
    assert y.shape == (2, 3, 128)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("m_rows", [2, 4, 5, 8, 12, 16, 17])
def test_ops_gemv_imma_m16_routing(
    monkeypatch, bits: int, subspace_dim: int, m_rows: int
):
    """Both batched_preq and trellis_gemm_t2tc route M=2..16 to mate_cuda_trellis_ih4_imma_m8."""
    calls: list[str] = []

    def fake_imma(
        x_2d, sc_2d, packed, tile_scales, lut_f32,
        out_features, padded_in, b, l_depth, a0, a1, sub_dim,
        res_2d, code, svh, x_bias=None,
    ):
        del x_bias
        calls.append(f"imma:{x_2d.shape[0]}:{b}:{sub_dim}")
        return torch.zeros((x_2d.shape[0], out_features), dtype=torch.bfloat16)

    def fake_dp4a(
        x_2d, sc_2d, packed, tile_scales, lut_f32,
        out_features, padded_in, b, l_depth, a0, a1, sub_dim,
        code, res_2d, xb_2d, svh,
    ):
        calls.append(f"dp4a:{x_2d.shape[0]}")
        return torch.zeros((x_2d.shape[0], out_features), dtype=torch.bfloat16)

    def fake_t2tc_cpp(
        x_2d, xs_2d, packed_u32, tile_scales, lut_f32, res_2d,
        out_features, padded_in, sub_dim, b, l_depth, a0, a1, code,
        use_nvfp4_sm120a, deterministic, fp4_act_mode,
    ):
        calls.append(f"t2tc_cpp:{x_2d.shape[0]}")
        return torch.zeros((x_2d.shape[0], out_features), dtype=torch.bfloat16)

    fake_ext = SimpleNamespace(
        mate_cuda_trellis_ih4_imma_m8=fake_imma,
        mate_cuda_trellis_gemv_v3_i8_batched_preq=fake_dp4a,
        mate_cuda_trellis_gemv_v3_i8_preq=fake_dp4a,
        mate_cuda_trellis_gemm_t2tc=fake_t2tc_cpp,
    )
    monkeypatch.delenv("MATE_FORCE_T2TC", raising=False)
    monkeypatch.setattr(_ops_gemv, "get_cuda_ext", lambda: fake_ext)
    monkeypatch.setattr(_ops_gemv, "_use_direct_ext", lambda: True)
    monkeypatch.setattr(_ops_gemv, "_device_is_sm80_plus", lambda _dev: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    padded_in = 256
    out_features = 128
    n_groups = padded_in // subspace_dim
    a0 = IH4_DP4A_MULT & 0xFFFF
    a1 = (IH4_DP4A_MULT >> 16) & 0xFFFF

    x_i8 = torch.zeros((1, m_rows, padded_in), dtype=torch.int8)
    x_sc = torch.ones((1, m_rows, n_groups), dtype=torch.float32)
    packed = torch.zeros((64,), dtype=torch.uint8)
    tile_sc = torch.ones((64,), dtype=torch.float16)
    lut = torch.ones((1,), dtype=torch.float32)

    monkeypatch.delenv("MATE_USE_IMMA_M8", raising=False)
    monkeypatch.delenv("MATE_BATCHED_KERNEL", raising=False)
    monkeypatch.delenv("MATE_IMMA_STREAMK", raising=False)
    y_batched_default = _ops_gemv.trellis_gemv_v3_i8_batched_preq(
        x_i8, x_sc, packed, tile_sc, lut,
        out_features=out_features, padded_in=padded_in,
        bits=bits, trellis_depth=10, a0=a0, a1=a1,
        subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
    )
    assert y_batched_default.shape == (1, m_rows, out_features)
    expected_default = (
        f"imma:{m_rows}:{bits}:{subspace_dim}" if 5 <= m_rows <= 16 else f"dp4a:{m_rows}"
    )
    assert calls == [expected_default]
    calls.clear()

    monkeypatch.setenv("MATE_IMMA_STREAMK", "0")
    y_batched_no_sk = _ops_gemv.trellis_gemv_v3_i8_batched_preq(
        x_i8, x_sc, packed, tile_sc, lut,
        out_features=out_features, padded_in=padded_in,
        bits=bits, trellis_depth=10, a0=a0, a1=a1,
        subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
    )
    assert y_batched_no_sk.shape == (1, m_rows, out_features)
    if bits == 3 and subspace_dim == 128 and m_rows <= 8:
        expected_no_sk = f"dp4a:{m_rows}"
    else:
        expected_no_sk = (
            f"imma:{m_rows}:{bits}:{subspace_dim}" if 5 <= m_rows <= 16 else f"dp4a:{m_rows}"
        )
    assert calls == [expected_no_sk]
    calls.clear()
    monkeypatch.delenv("MATE_IMMA_STREAMK", raising=False)

    monkeypatch.setenv("MATE_USE_IMMA_M8", "0")
    y_batched_dp4a = _ops_gemv.trellis_gemv_v3_i8_batched_preq(
        x_i8, x_sc, packed, tile_sc, lut,
        out_features=out_features, padded_in=padded_in,
        bits=bits, trellis_depth=10, a0=a0, a1=a1,
        subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
    )
    assert y_batched_dp4a.shape == (1, m_rows, out_features)
    assert calls == [f"dp4a:{m_rows}"]
    calls.clear()

    monkeypatch.setenv("MATE_USE_IMMA_M8", "1")
    y_batched = _ops_gemv.trellis_gemv_v3_i8_batched_preq(
        x_i8, x_sc, packed, tile_sc, lut,
        out_features=out_features, padded_in=padded_in,
        bits=bits, trellis_depth=10, a0=a0, a1=a1,
        subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
    )
    assert y_batched.shape == (1, m_rows, out_features)
    expected_batched = (
        f"imma:{m_rows}:{bits}:{subspace_dim}" if m_rows <= 16 else f"dp4a:{m_rows}"
    )
    assert calls == [expected_batched]
    calls.clear()

    y_t2tc = _ops_gemv.trellis_gemm_t2tc(
        x_i8, x_sc, packed, tile_sc, lut,
        out_features=out_features, padded_in=padded_in,
        bits=bits, trellis_depth=10, a0=a0, a1=a1,
        subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
    )
    assert y_t2tc.shape == (1, m_rows, out_features)
    expected_t2tc = (
        f"imma:{m_rows}:{bits}:{subspace_dim}" if m_rows <= 16 else f"t2tc_cpp:{m_rows}"
    )
    assert calls == [expected_t2tc]


def _imma_m16_poly_alu_s8_reference(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    *,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    split_k: int = 2,
) -> torch.Tensor:
    """Bit-exact Python model of imma_xsum_kernel + N_TILES={1,2} Swap-AB Poly-ALU s8 IMMA."""
    batch_m = x_i8.shape[0]
    n_groups = padded_in // subspace_dim
    tile_rows = 256 // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    n_tiles = 1 if batch_m <= 8 else 2
    ih4_mult = ((a1 & 0xFFFF) << 16) | (a0 & 0xFFFF)
    w_scale_mul = 2.0 * float(lut_f32[0].item())

    x_i32 = x_i8.to(torch.int32).reshape(batch_m, n_groups, subspace_dim)
    x_sum_gmem = x_i32.sum(dim=-1)

    pk_flat = packed.reshape(total_blocks, n_groups, -1)
    mask_l = (1 << trellis_depth) - 1
    m_tail = trellis_depth - bits

    s_tiles = torch.empty(
        (total_blocks, n_groups, tile_rows, subspace_dim), dtype=torch.int32
    )
    for blk in range(total_blocks):
        for g in range(n_groups):
            raw_bytes = bytes(pk_flat[blk, g].tolist())
            total_bits = len(raw_bytes) * 8
            val = int.from_bytes(raw_bytes, byteorder="little")
            states = []
            for elem in range(256):
                bit_pos = elem * bits - m_tail
                if bit_pos >= 0:
                    q = (val >> bit_pos) & mask_l
                else:
                    lo_bits = -bit_pos
                    lo = (val >> (total_bits - lo_bits)) & ((1 << lo_bits) - 1)
                    hi = (val & ((1 << (trellis_depth - lo_bits)) - 1)) << lo_bits
                    q = hi | lo
                h = (q * ih4_mult) & 0xFFFFFFFF
                b_sum = (
                    (h & 0xFF)
                    + ((h >> 8) & 0xFF)
                    + ((h >> 16) & 0xFF)
                    + ((h >> 24) & 0xFF)
                )
                dp4a_res = (64 * b_sum + 0x00008080) & 0xFFFFFFFF
                byte1 = (dp4a_res >> 8) & 0xFF
                s_q = byte1 - 256 if byte1 >= 128 else byte1
                states.append(s_q)
            s_tiles[blk, g] = torch.tensor(states, dtype=torch.int32).reshape(
                tile_rows, subspace_dim
            )

    g_per = ((n_groups + split_k - 1) // split_k + 3) & ~3
    partials = torch.zeros((split_k, batch_m, out_features), dtype=torch.float32)
    ts_f32 = tile_scales.reshape(total_blocks, n_groups).to(torch.float32)
    xs_f32 = x_scales.reshape(batch_m, n_groups).to(torch.float32)

    for sk in range(split_k):
        g_start = sk * g_per
        g_end = min(g_start + g_per, n_groups)
        for g in range(g_start, g_end):
            w_g = s_tiles[:, g].reshape(total_blocks * tile_rows, subspace_dim)[
                :out_features
            ]
            ws_g = (
                ts_f32[:, g]
                .unsqueeze(1)
                .expand(total_blocks, tile_rows)
                .reshape(-1)[:out_features]
                * w_scale_mul
            )
            for nt in range(n_tiles):
                m_lo = nt * 8
                m_hi = min(m_lo + 8, batch_m)
                if m_lo >= m_hi:
                    continue
                b_tile = torch.zeros((8, subspace_dim), dtype=torch.int32)
                b_tile[: m_hi - m_lo] = x_i32[m_lo:m_hi, g]
                tmp = w_g @ b_tile.t()
                valid_tmp = tmp[:, : m_hi - m_lo].t()
                dots = (valid_tmp * 2) + x_sum_gmem[m_lo:m_hi, g].unsqueeze(1)
                scale_mat = xs_f32[m_lo:m_hi, g].unsqueeze(1) * ws_g.unsqueeze(0)
                partials[sk, m_lo:m_hi] += dots.to(torch.float32) * scale_mat

    return partials.sum(dim=0)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("m_rows", [2, 4, 8, 12, 16])
def test_imma_m16_cpu_reference_parity(bits: int, subspace_dim: int, m_rows: int):
    """Verify Poly-ALU Swap-AB s8 + xsum + N_TILES={1,2} + split-K matches Mojo CPU reference."""
    from mate.quantize import quantize_matrix

    torch.manual_seed(1000 + bits * 100 + subspace_dim + m_rows)
    padded_in = 640
    out_features = 96
    w = torch.randn((out_features, padded_in), dtype=torch.float32)
    qm = quantize_matrix(
        w,
        bits=bits,
        trellis_depth=10,
        subspace_dim=subspace_dim,
        poly_alu=True,
        skip_input_rotation=True,
    )
    mod = TrellisLinear(qm, input_already_rotated=True)
    assert mod._is_poly_alu

    x_rot = torch.randn((m_rows, padded_in), dtype=torch.float32)
    x_i8, x_scales = _ops_gemv.quantize_rotated_i8(x_rot, subspace_dim=subspace_dim)

    n_groups = padded_in // subspace_dim
    x_rot_deq = (
        x_i8.to(torch.float32).reshape(m_rows, n_groups, subspace_dim)
        * x_scales.to(torch.float32).reshape(m_rows, n_groups, 1)
    ).reshape(m_rows, padded_in)
    mojo_ref = mod(x_rot_deq).to(torch.float32)

    imma_sk1 = _imma_m16_poly_alu_s8_reference(
        x_i8,
        x_scales,
        mod.packed,
        mod.tile_scales,
        mod.lut_f32,
        out_features=out_features,
        padded_in=padded_in,
        bits=bits,
        trellis_depth=mod.trellis_depth,
        a0=mod.a0,
        a1=mod.a1,
        subspace_dim=subspace_dim,
        split_k=1,
    )
    imma_sk3 = _imma_m16_poly_alu_s8_reference(
        x_i8,
        x_scales,
        mod.packed,
        mod.tile_scales,
        mod.lut_f32,
        out_features=out_features,
        padded_in=padded_in,
        bits=bits,
        trellis_depth=mod.trellis_depth,
        a0=mod.a0,
        a1=mod.a1,
        subspace_dim=subspace_dim,
        split_k=3,
    )
    assert imma_sk1.shape == (m_rows, out_features)
    assert torch.allclose(imma_sk1, imma_sk3, atol=1e-5, rtol=1e-5)

    cos = torch.nn.functional.cosine_similarity(
        imma_sk1.flatten(), mojo_ref.flatten(), dim=0
    ).item()
    rel_err = float(((imma_sk1 - mojo_ref).norm() / mojo_ref.norm()).item())
    assert cos > 0.9998
    assert rel_err < 0.015

    if torch.cuda.is_available() and cuda_ext.is_available():
        mod_cu = mod.cuda()
        x_i8_cu = x_i8.cuda()
        x_sc_cu = x_scales.cuda()
        y_cu = _ops_gemv.trellis_ih4_imma_m8(
            x_i8_cu,
            x_sc_cu,
            mod_cu.packed,
            mod_cu.tile_scales,
            mod_cu.lut_f32,
            out_features=out_features,
            padded_in=padded_in,
            bits=bits,
            trellis_depth=mod.trellis_depth,
            a0=mod.a0,
            a1=mod.a1,
            subspace_dim=subspace_dim,
            out_dtype=torch.float32,
        ).cpu()
        assert torch.allclose(y_cu, imma_sk1, atol=1e-3, rtol=1e-3)


def test_imma_b3_pairlut_bit_exact_equivalence():
    """Verify 13-bit Pair-LUT decode matches 4-way Poly-ALU imma_decode4_b3_s8 bit-for-bit."""

    def dp4a_u8u8(a: int, b: int, c: int) -> int:
        acc = c & 0xFFFFFFFF
        for i in range(4):
            ua = (a >> (i * 8)) & 0xFF
            ub = (b >> (i * 8)) & 0xFF
            acc = (acc + ua * ub) & 0xFFFFFFFF
        return acc

    def byte_perm_3351(r0: int, r1: int) -> int:
        b0 = (r0 >> 8) & 0xFF
        b1 = (r1 >> 8) & 0xFF
        b2 = (r0 >> 24) & 0xFF
        b3 = (r0 >> 24) & 0xFF
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    def decode4_poly_alu(win: int, ih4_mult: int) -> int:
        r0 = dp4a_u8u8(((win & 0x3FF) * ih4_mult) & 0xFFFFFFFF, 0x40404040, 0x00008080)
        r1 = dp4a_u8u8((((win >> 3) & 0x3FF) * ih4_mult) & 0xFFFFFFFF, 0x40404040, 0x00008080)
        r2 = dp4a_u8u8((((win >> 6) & 0x3FF) * ih4_mult) & 0xFFFFFFFF, 0x40404040, 0x00008080)
        r3 = dp4a_u8u8((((win >> 9) & 0x3FF) * ih4_mult) & 0xFFFFFFFF, 0x40404040, 0x00008080)
        p01 = byte_perm_3351(r0, r1)
        p23 = byte_perm_3351(r2, r3)
        return (p01 & 0xFFFF) | ((p23 & 0xFFFF) << 16)

    def build_pair_lut(ih4_mult: int) -> list[int]:
        lut = [0] * 8192
        for idx in range(8192):
            q0 = idx & 0x3FF
            q1 = (idx >> 3) & 0x3FF
            r0 = dp4a_u8u8((q0 * ih4_mult) & 0xFFFFFFFF, 0x40404040, 0x00008080)
            r1 = dp4a_u8u8((q1 * ih4_mult) & 0xFFFFFFFF, 0x40404040, 0x00008080)
            p01 = byte_perm_3351(r0, r1)
            assert (p01 >> 16) == 0
            lut[idx] = p01 & 0xFFFF
        return lut

    def decode4_lut(win: int, lut: list[int]) -> int:
        p01 = lut[win & 0x1FFF]
        p23 = lut[(win >> 6) & 0x1FFF]
        return p01 | (p23 << 16)

    for mult in (IH4_DP4A_MULT, 0x12345678):
        sh_pair_lut = build_pair_lut(mult)
        # Exhaustive check across all 8192 Pair-LUT indices (both low and high pairs).
        for idx in range(8192):
            win_lo = idx | (((idx * 37 + 13) & 0x3F) << 13)
            assert decode4_lut(win_lo, sh_pair_lut) == decode4_poly_alu(win_lo, mult)
            win_hi = (idx << 6) | ((idx * 19 + 5) & 0x3F)
            assert decode4_lut(win_hi, sh_pair_lut) == decode4_poly_alu(win_hi, mult)

    # End-to-end 256-element 3-bit L=10 tile unpack check through sh_w stride-100 layout.
    rng = torch.Generator().manual_seed(2026)
    raw_bytes = bytes(torch.randint(0, 256, (96,), generator=rng, dtype=torch.uint8).tolist())
    sh_tile = [
        int.from_bytes(raw_bytes[i * 4 : (i + 1) * 4], "little") for i in range(24)
    ]
    sh_pair_lut = build_pair_lut(IH4_DP4A_MULT)

    def funnelshift_r(lo: int, hi: int, shift: int) -> int:
        return (((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)) >> shift & 0xFFFFFFFF

    decoded_elems = [0] * 256
    for s in range(8):
        w0_off = s * 3
        prev_off = 23 if s == 0 else (s * 3 - 1)
        w0 = sh_tile[w0_off]
        w1 = sh_tile[w0_off + 1]
        for tid_in_grp in range(4):
            prev_or_w2 = sh_tile[prev_off if tid_in_grp == 0 else (w0_off + 2)]
            if tid_in_grp == 0:
                win0 = funnelshift_r(prev_or_w2, w0, 25)
                win16 = w1 >> 9
            elif tid_in_grp == 1:
                win0 = w0 >> 5
                win16 = funnelshift_r(w1, prev_or_w2, 21)
            elif tid_in_grp == 2:
                win0 = funnelshift_r(w0, w1, 17)
                win16 = prev_or_w2 >> 1
            else:
                win0 = funnelshift_r(w0, w1, 29)
                win16 = prev_or_w2 >> 13
            a_k0 = decode4_lut(win0, sh_pair_lut)
            a_k16 = decode4_lut(win16, sh_pair_lut)
            assert a_k0 == decode4_poly_alu(win0, IH4_DP4A_MULT)
            assert a_k16 == decode4_poly_alu(win16, IH4_DP4A_MULT)
            for j in range(4):
                b0 = (a_k0 >> (j * 8)) & 0xFF
                b16 = (a_k16 >> (j * 8)) & 0xFF
                decoded_elems[s * 32 + tid_in_grp * 4 + j] = b0 - 256 if b0 >= 128 else b0
                decoded_elems[s * 32 + 16 + tid_in_grp * 4 + j] = (
                    b16 - 256 if b16 >= 128 else b16
                )

    # Compare against direct 768-bit circular state extraction reference.
    val = int.from_bytes(raw_bytes, "little")
    for elem in range(256):
        bit_pos = elem * 3 - 7
        if bit_pos >= 0:
            q = (val >> bit_pos) & 0x3FF
        else:
            lo_bits = -bit_pos
            lo = (val >> (768 - lo_bits)) & ((1 << lo_bits) - 1)
            hi = (val & ((1 << (10 - lo_bits)) - 1)) << lo_bits
            q = hi | lo
        r = dp4a_u8u8((q * IH4_DP4A_MULT) & 0xFFFFFFFF, 0x40404040, 0x00008080)
        byte1 = (r >> 8) & 0xFF
        expected = byte1 - 256 if byte1 >= 128 else byte1
        assert decoded_elems[elem] == expected


def test_imma_xsum_from_xbias_bit_exact():
    """Verify imma_xsum_from_xbias recovers exact sum for all s in [-16384, +16384]."""

    def to_i32(x: int) -> int:
        x &= 0xFFFFFFFF
        return x - 0x100000000 if x >= 0x80000000 else x

    def imma_xsum_from_xbias(xb: int) -> int:
        v = to_i32(-xb)
        hi = to_i32((v * -2139062143) >> 32)
        return to_i32((to_i32(hi + v) >> 7) - (v >> 31))

    for s in range(-16384, 16385):
        xb = -255 * s
        assert imma_xsum_from_xbias(xb) == s

    # Verify two 64-element blocks recover the exact 128-element group sum.
    rng = torch.Generator().manual_seed(2027)
    x_i8 = torch.randint(-127, 128, (8, 256), generator=rng, dtype=torch.int8)
    s64 = x_i8.to(torch.int32).reshape(8, 4, 64).sum(dim=-1)
    xb64 = -255 * s64
    s128_expected = x_i8.to(torch.int32).reshape(8, 2, 128).sum(dim=-1)
    for m in range(8):
        for g in range(2):
            got = imma_xsum_from_xbias(int(xb64[m, 2 * g].item())) + imma_xsum_from_xbias(
                int(xb64[m, 2 * g + 1].item())
            )
            assert got == int(s128_expected[m, g].item())


@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("use_direct", [True, False])
def test_batched_preq_forwards_x_bias_to_imma(
    monkeypatch, subspace_dim: int, use_direct: bool
):
    """trellis_gemv_v3_i8_batched_preq forwards int32 x_bias to mate_cuda_trellis_ih4_imma_m8."""
    seen: list[tuple[int, torch.Tensor | None]] = []

    def fake_imma(*args):
        xb = args[15] if len(args) > 15 else None
        seen.append((len(args), xb))
        return torch.zeros((args[0].shape[0], args[5]), dtype=torch.bfloat16)

    fake_ext = SimpleNamespace(mate_cuda_trellis_ih4_imma_m8=fake_imma)
    monkeypatch.setenv("MATE_USE_IMMA_M8", "1")
    monkeypatch.setattr(_ops_gemv, "get_cuda_ext", lambda: fake_ext)
    monkeypatch.setattr(_ops_gemv, "_use_direct_ext", lambda: use_direct)
    monkeypatch.setattr(_ops_gemv, "_device_is_sm80_plus", lambda _dev: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    padded_in = 256
    out_features = 128
    m_rows = 8
    n_groups = padded_in // subspace_dim
    n_blocks_64 = padded_in // 64
    a0 = IH4_DP4A_MULT & 0xFFFF
    a1 = (IH4_DP4A_MULT >> 16) & 0xFFFF

    x_i8 = torch.zeros((1, m_rows, padded_in), dtype=torch.int8)
    x_sc = torch.ones((1, m_rows, n_groups), dtype=torch.float32)
    x_bias = torch.full((1, m_rows, n_blocks_64), -255, dtype=torch.int32)
    packed = torch.zeros((64,), dtype=torch.uint8)
    tile_sc = torch.ones((64,), dtype=torch.float16)
    lut = torch.ones((1,), dtype=torch.float32)

    y = _ops_gemv.trellis_gemv_v3_i8_batched_preq(
        x_i8,
        x_sc,
        packed,
        tile_sc,
        lut,
        out_features=out_features,
        padded_in=padded_in,
        bits=3,
        trellis_depth=10,
        a0=a0,
        a1=a1,
        subspace_dim=subspace_dim,
        out_dtype=torch.bfloat16,
        x_bias=x_bias,
    )
    assert y.shape == (1, m_rows, out_features)
    assert len(seen) == 1
    assert seen[0][0] == 16
    assert seen[0][1] is not None
    assert tuple(seen[0][1].shape) == (m_rows, n_blocks_64)
    assert seen[0][1].dtype == torch.int32

    seen.clear()
    y_no_xb = _ops_gemv.trellis_gemv_v3_i8_batched_preq(
        x_i8,
        x_sc,
        packed,
        tile_sc,
        lut,
        out_features=out_features,
        padded_in=padded_in,
        bits=3,
        trellis_depth=10,
        a0=a0,
        a1=a1,
        subspace_dim=subspace_dim,
        out_dtype=torch.bfloat16,
        x_bias=None,
    )
    assert y_no_xb.shape == (1, m_rows, out_features)
    assert len(seen) == 1
    assert seen[0][0] == 15
    assert seen[0][1] is None


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("m_rows", [2, 4, 8, 16])
def test_batched_kernel_env_dispatch(monkeypatch, bits: int, m_rows: int):
    """Verify MATE_BATCHED_KERNEL=streamk|imma|batched and MATE_USE_IMMA_M8=1|0 dispatch."""
    calls: list[str] = []

    def fake_imma(*args):
        calls.append(f"imma:{args[0].shape[0]}:{args[7]}")
        return torch.zeros((args[0].shape[0], args[5]), dtype=torch.bfloat16)

    def fake_batched(*args):
        calls.append(f"streamk_or_batched:{args[0].shape[0]}:{args[7]}")
        return torch.zeros((args[0].shape[0], args[5]), dtype=torch.bfloat16)

    def fake_t2tc_cpp(*args):
        calls.append(f"t2tc:{args[0].shape[0]}")
        return torch.zeros((args[0].shape[0], args[6]), dtype=torch.bfloat16)

    fake_ext = SimpleNamespace(
        mate_cuda_trellis_ih4_imma_m8=fake_imma,
        mate_cuda_trellis_gemv_v3_i8_batched_preq=fake_batched,
        mate_cuda_trellis_gemv_v3_i8_preq=fake_batched,
        mate_cuda_trellis_gemm_t2tc=fake_t2tc_cpp,
    )
    monkeypatch.delenv("MATE_FORCE_T2TC", raising=False)
    monkeypatch.setattr(_ops_gemv, "get_cuda_ext", lambda: fake_ext)
    monkeypatch.setattr(_ops_gemv, "_use_direct_ext", lambda: True)
    monkeypatch.setattr(_ops_gemv, "_device_is_sm80_plus", lambda _dev: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    padded_in = 256
    out_features = 128
    subspace_dim = 64
    n_groups = padded_in // subspace_dim
    a0 = IH4_DP4A_MULT & 0xFFFF
    a1 = (IH4_DP4A_MULT >> 16) & 0xFFFF

    x_i8 = torch.zeros((m_rows, padded_in), dtype=torch.int8)
    x_sc = torch.ones((m_rows, n_groups), dtype=torch.float32)
    packed = torch.zeros((64,), dtype=torch.uint8)
    tile_sc = torch.ones((64,), dtype=torch.float16)
    lut = torch.ones((1,), dtype=torch.float32)

    def call_batched():
        return _ops_gemv.trellis_gemv_v3_i8_batched_preq(
            x_i8, x_sc, packed, tile_sc, lut,
            out_features=out_features, padded_in=padded_in,
            bits=bits, trellis_depth=10, a0=a0, a1=a1,
            subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
        )

    # 1. MATE_BATCHED_KERNEL=streamk forces batched Stream-K path for both 3-bit and 4-bit.
    monkeypatch.delenv("MATE_USE_IMMA_M8", raising=False)
    monkeypatch.setenv("MATE_BATCHED_KERNEL", "streamk")
    call_batched()
    assert calls == [f"streamk_or_batched:{m_rows}:{bits}"]
    calls.clear()

    # 2. MATE_BATCHED_KERNEL=batched forces legacy non-Stream-K DP4A path (handled in C++).
    monkeypatch.setenv("MATE_BATCHED_KERNEL", "batched")
    call_batched()
    assert calls == [f"streamk_or_batched:{m_rows}:{bits}"]
    calls.clear()

    # 3. MATE_BATCHED_KERNEL=imma forces IMMA path across M=2..16.
    monkeypatch.setenv("MATE_BATCHED_KERNEL", "imma")
    call_batched()
    assert calls == [f"imma:{m_rows}:{bits}"]
    calls.clear()

    # 4. Explicit MATE_USE_IMMA_M8=1 overrides MATE_BATCHED_KERNEL=streamk for A/B benchmarking.
    monkeypatch.setenv("MATE_BATCHED_KERNEL", "streamk")
    monkeypatch.setenv("MATE_USE_IMMA_M8", "1")
    call_batched()
    assert calls == [f"imma:{m_rows}:{bits}"]
    calls.clear()

    # 5. Explicit MATE_USE_IMMA_M8=0 routes to batched path when MATE_BATCHED_KERNEL unset.
    monkeypatch.delenv("MATE_BATCHED_KERNEL", raising=False)
    monkeypatch.setenv("MATE_USE_IMMA_M8", "0")
    call_batched()
    assert calls == [f"streamk_or_batched:{m_rows}:{bits}"]
    calls.clear()

    # 6. Default trellis_gemm_t2tc routes M=2..4 to batched Stream-K DP4A and M=5..16
    #    to Stream-K IMMA for both s=64 and s=128 (3-bit and 4-bit) when Stream-K IMMA is active.
    monkeypatch.delenv("MATE_USE_IMMA_M8", raising=False)
    monkeypatch.delenv("MATE_BATCHED_KERNEL", raising=False)
    monkeypatch.delenv("MATE_IMMA_STREAMK", raising=False)
    _ops_gemv.trellis_gemm_t2tc(
        x_i8, x_sc, packed, tile_sc, lut,
        out_features=out_features, padded_in=padded_in,
        bits=bits, trellis_depth=10, a0=a0, a1=a1,
        subspace_dim=64, out_dtype=torch.bfloat16,
    )
    expected_t2tc = (
        f"streamk_or_batched:{m_rows}:{bits}" if m_rows <= 4 else f"imma:{m_rows}:{bits}"
    )
    assert calls == [expected_t2tc]
    calls.clear()

    x_sc_128 = torch.ones((m_rows, padded_in // 128), dtype=torch.float32)
    _ops_gemv.trellis_gemm_t2tc(
        x_i8, x_sc_128, packed, tile_sc, lut,
        out_features=out_features, padded_in=padded_in,
        bits=bits, trellis_depth=10, a0=a0, a1=a1,
        subspace_dim=128, out_dtype=torch.bfloat16,
    )
    assert calls == [expected_t2tc]
    calls.clear()

    # 7. 4-bit L=12 bypasses DP4A (which only supports L<=10) and routes M=2..16 to IMMA.
    if bits == 4:
        _ops_gemv.trellis_gemm_t2tc(
            x_i8, x_sc_128, packed, tile_sc, lut,
            out_features=out_features, padded_in=padded_in,
            bits=4, trellis_depth=12, a0=a0, a1=a1,
            subspace_dim=128, out_dtype=torch.bfloat16,
        )
        assert calls == [f"imma:{m_rows}:4"]
        calls.clear()


@pytest.mark.parametrize(
    ("out_features", "n_groups", "subspace_dim", "m_rows", "sm_count"),
    [
        # Small-N Qwen3.8-27B shapes on RTX 5090 (170 SMs): heavy boundary splitting.
        (5120, 80, 64, 4, 170),
        (1024, 80, 64, 8, 170),
        (5120, 40, 128, 16, 170),
        # Non-power-of-2 / odd total_blocks / n_groups % 4 != 0 / tail out_features.
        (103, 13, 64, 3, 58),
        (75, 7, 128, 6, 32),
        (17, 5, 64, 12, 16),
        (64, 2, 128, 2, 58),
    ],
)
def test_streamk_batched_partition_and_counter_equivalence(
    out_features: int,
    n_groups: int,
    subspace_dim: int,
    m_rows: int,
    sm_count: int,
):
    """Verify Stream-K batched unit partitioning, boundary accumulation, and self-resetting counters."""
    tile_rows = 256 // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    units_per_tile = (n_groups + 3) >> 2
    total_units = total_blocks * units_per_tile
    m_batch = 4 if m_rows <= 4 else (8 if m_rows <= 8 else 16)
    occ_ctas = 6 if m_batch <= 8 else 4
    warps_per_block = 4

    max_ctas = total_units // warps_per_block
    assert max_ctas >= 1
    gx = sm_count * occ_ctas
    if gx > max_ctas:
        gx = (max_ctas // sm_count) * sm_count if max_ctas >= sm_count else max_ctas
    gx = max(gx, 1)
    num_warps = gx * warps_per_block
    assert num_warps <= total_units

    gen = torch.Generator().manual_seed(out_features * 13 + n_groups * 7 + m_rows)
    # Per-group tile contributions: shape [total_blocks, tile_rows, n_groups, m_rows]
    group_contribs = torch.randn(
        (total_blocks, tile_rows, n_groups, m_rows), generator=gen, dtype=torch.float32
    )
    svh = torch.randn((out_features,), generator=gen, dtype=torch.float32)
    residual = torch.randn((m_rows, out_features), generator=gen, dtype=torch.float32)

    ref_full = group_contribs.sum(dim=2).reshape(total_blocks * tile_rows, m_rows)[:out_features].t()
    ref_out = ref_full * svh.unsqueeze(0) + residual

    # Persistent double-buffered scratch workspace across 3 consecutive launches (slots 0, 1, 0).
    accum_ws = [
        torch.zeros((total_blocks, tile_rows, m_batch), dtype=torch.float32),
        torch.zeros((total_blocks, tile_rows, m_batch), dtype=torch.float32),
    ]
    count_ws = [
        [0] * total_blocks,
        [0] * total_blocks,
    ]

    for launch_idx in range(3):
        slot = launch_idx & 1
        accum_slot = accum_ws[slot]
        count_slot = count_ws[slot]
        y_out = torch.full((m_rows, out_features), float("nan"), dtype=torch.float32)
        covered = [[0] * n_groups for _ in range(total_blocks)]
        write_count = [0] * out_features

        # Run warps in reversed order on odd launches to stress atomic arrival orderings.
        warp_order = range(num_warps - 1, -1, -1) if (launch_idx & 1) else range(num_warps)
        for wid in warp_order:
            u0 = (total_units * wid) // num_warps
            u1 = (total_units * (wid + 1)) // num_warps
            assert u0 < u1
            tile_idx = u0 // units_per_tile
            tile_u0 = tile_idx * units_per_tile
            u = u0
            while u < u1:
                tile_u1 = tile_u0 + units_per_tile
                seg_u1 = u1 if u1 < tile_u1 else tile_u1
                g_start = (u - tile_u0) * 4
                g_end = min((seg_u1 - tile_u0) * 4, n_groups)
                assert g_start < g_end
                for g in range(g_start, g_end):
                    covered[tile_idx][g] += 1

                # Partial sum across [g_start, g_end) for all TILE_ROWS x m_rows.
                partial = group_contribs[tile_idx, :, g_start:g_end, :].sum(dim=1)
                is_full_tile = (u == tile_u0) and (seg_u1 == tile_u1)
                if is_full_tile:
                    for rr in range(tile_rows):
                        r0 = tile_idx * tile_rows + rr
                        if r0 < out_features:
                            y_out[:, r0] = partial[rr] * svh[r0] + residual[:, r0]
                            write_count[r0] += 1
                else:
                    first_w = (num_warps * (tile_u0 + 1) - 1) // total_units
                    last_w = (num_warps * tile_u1 - 1) // total_units
                    expected_parts = last_w - first_w + 1
                    assert expected_parts >= 2
                    for rr in range(tile_rows):
                        r0 = tile_idx * tile_rows + rr
                        if r0 < out_features:
                            accum_slot[tile_idx, rr, :m_rows] += partial[rr]
                    prev = count_slot[tile_idx]
                    count_slot[tile_idx] = prev + 1
                    is_last = prev == expected_parts - 1
                    if is_last:
                        count_slot[tile_idx] = 0
                        for rr in range(tile_rows):
                            r0 = tile_idx * tile_rows + rr
                            if r0 < out_features:
                                tot = accum_slot[tile_idx, rr, :m_rows].clone()
                                accum_slot[tile_idx, rr, :m_rows] = 0.0
                                y_out[:, r0] = tot * svh[r0] + residual[:, r0]
                                write_count[r0] += 1

                u = seg_u1
                tile_idx += 1
                tile_u0 = tile_u1

        # Every (tile, g) computed exactly once, every row written exactly once, scratch reset to 0.
        assert all(all(c == 1 for c in row) for row in covered)
        assert all(w == 1 for w in write_count)
        assert all(c == 0 for c in count_slot)
        assert torch.equal(accum_slot, torch.zeros_like(accum_slot))
        assert torch.allclose(y_out, ref_out, atol=1e-4, rtol=1e-4)


def test_imma_streamk_b3_s64_smem_transpose_and_zero_bank_conflicts():
    """Verify 4-warp 384B coalesced ping-pong SMEM transpose matches imma_compute_group_step with 0 bank conflicts."""
    u4_per_tile = 6
    smem_stride = 30

    # 1. Verify zero bank conflicts across all 3 active 8-lane quarter-warps (0..7, 8..15, 16..23)
    #    on both STS.128 writes (sh.w[buf][w][lane]) and transposed LDS.128 reads (sh.w[buf][ld_t][w*6 + ld_u4]).
    for w in range(4):
        for q_start in (0, 8, 16):
            write_banks = [(w * smem_stride + lane) % 8 for lane in range(q_start, q_start + 8)]
            assert len(set(write_banks)) == 8
            read_banks = [
                ((lane // u4_per_tile) * smem_stride + w * u4_per_tile + (lane % u4_per_tile)) % 8
                for lane in range(q_start, q_start + 8)
            ]
            assert len(set(read_banks)) == 8

    # 2. Verify bit-exact equivalence between 4-warp ping-pong coalesced load/transpose and
    #    direct per-group loads across full 4-group chunks and partial tails (rem = 1, 2, 3, 4, 7).
    for n_groups in (1, 2, 3, 4, 7, 10):
        total_blocks = 5  # Test clamping when p_base + w >= total_blocks
        packed_u4 = [
            [[(blk * 1000 + g * 10 + u) for u in range(u4_per_tile)] for g in range(n_groups)]
            for blk in range(total_blocks)
        ]
        for q_idx in range(2):
            p_base = q_idx * 4
            sh_w = [[[0] * smem_stride for _ in range(4)] for _ in range(2)]
            buf_idx = 0
            for g in range(0, n_groups, 4):
                rem = min(4, n_groups - g)
                lim = 24 if rem >= 4 else rem * u4_per_tile
                # 4 warps each load 1 contiguous tile slice of `rem` groups (384 B when rem == 4).
                for w in range(4):
                    p_w = min(p_base + w, total_blocks - 1)
                    for lane in range(24):
                        if lane < lim:
                            grp_off = lane // u4_per_tile
                            u4_off = lane % u4_per_tile
                            sh_w[buf_idx][w][lane] = packed_u4[p_w][g + grp_off][u4_off]
                        else:
                            sh_w[buf_idx][w][lane] = 0
                # After __syncthreads(), warp w reads group g + w across all 4 tiles in imma_compute_group_step layout.
                for w in range(4):
                    g_w = g + w
                    if g_w < n_groups:
                        for lane in range(24):
                            ld_t = lane // u4_per_tile
                            ld_u4 = lane % u4_per_tile
                            got = sh_w[buf_idx][ld_t][w * u4_per_tile + ld_u4]
                            p_expected = min(p_base + ld_t, total_blocks - 1)
                            expected = packed_u4[p_expected][g_w][ld_u4]
                            assert got == expected
                buf_idx ^= 1


@pytest.mark.parametrize(
    ("out_features", "n_groups", "m_rows", "sm_count"),
    [
        # Real Qwen3.8-27B / Gemma4 3-bit s=64 shapes on RTX 5090 (170 SMs) and RTX 4090 (128 SMs).
        (5120, 80, 8, 170),
        (5120, 80, 16, 170),
        (1024, 80, 5, 170),
        (5120, 80, 12, 128),
        # Tail out_features (not multiple of 16), tail n_groups (not multiple of 4), small SM counts.
        (103, 13, 6, 58),
        (17, 5, 11, 16),
        (15, 3, 2, 16),
        (32, 1, 9, 8),
    ],
)
def test_imma_streamk_b3_s64_partition_and_counter_equivalence(
    out_features: int,
    n_groups: int,
    m_rows: int,
    sm_count: int,
):
    """Verify CTA-level Stream-K IMMA quad partitioning, 4-warp sh.red reduction, and self-resetting scratch."""
    total_quads = (out_features + 15) // 16
    units_per_quad = (n_groups + 3) >> 2
    total_units = total_quads * units_per_quad
    n_tiles = 1 if m_rows <= 8 else 2
    m_cap = n_tiles * 8
    occ_ctas = 6 if m_rows <= 8 else 4

    num_ctas = sm_count * occ_ctas
    if num_ctas > total_units:
        num_ctas = (total_units // sm_count) * sm_count if total_units >= sm_count else total_units
    num_ctas = max(num_ctas, 1)
    assert 1 <= num_ctas <= total_units

    gen = torch.Generator().manual_seed(out_features * 17 + n_groups * 11 + m_rows)
    # Per-group contributions: [total_quads, 16, n_groups, m_rows]
    group_contribs = torch.randn(
        (total_quads, 16, n_groups, m_rows), generator=gen, dtype=torch.float32
    )
    svh = torch.randn((out_features,), generator=gen, dtype=torch.float32)
    residual = torch.randn((m_rows, out_features), generator=gen, dtype=torch.float32)

    ref_full = group_contribs.sum(dim=2).reshape(total_quads * 16, m_rows)[:out_features].t()
    ref_out = ref_full * svh.unsqueeze(0) + residual

    # Persistent double-buffered [2, total_quads * 256] fp32 + [2, total_quads] int32 workspace.
    accum_ws = [
        torch.zeros((total_quads, 16 * m_cap), dtype=torch.float32),
        torch.zeros((total_quads, 16 * m_cap), dtype=torch.float32),
    ]
    count_ws = [
        [0] * total_quads,
        [0] * total_quads,
    ]

    for launch_idx in range(3):
        slot = launch_idx & 1
        accum_slot = accum_ws[slot]
        count_slot = count_ws[slot]
        y_out = torch.full((m_rows, out_features), float("nan"), dtype=torch.float32)
        covered = [[0] * n_groups for _ in range(total_quads)]
        write_count = [0] * out_features

        cta_order = range(num_ctas - 1, -1, -1) if (launch_idx & 1) else range(num_ctas)
        for cta_id in cta_order:
            u0 = (total_units * cta_id) // num_ctas
            u1 = (total_units * (cta_id + 1)) // num_ctas
            assert u0 < u1
            q_idx = u0 // units_per_quad
            quad_u0 = q_idx * units_per_quad
            u = u0
            while u < u1:
                quad_u1 = quad_u0 + units_per_quad
                seg_u1 = u1 if u1 < quad_u1 else quad_u1
                g_start = (u - quad_u0) * 4
                g_end = min((seg_u1 - quad_u0) * 4, n_groups)
                assert g_start < g_end

                # Model 4 warps each accumulating g = g_start + 4*k + w into sh.red[w][16][m_cap].
                sh_red = torch.zeros((4, 16, m_cap), dtype=torch.float32)
                for g in range(g_start, g_end, 4):
                    for w in range(4):
                        g_w = g + w
                        if g_w < g_end:
                            covered[q_idx][g_w] += 1
                            sh_red[w, :, :m_rows] += group_contribs[q_idx, :, g_w, :]

                cta_sum = sh_red.sum(dim=0)  # [16, m_cap]
                row_base = q_idx * 16
                is_full_quad = (u == quad_u0) and (seg_u1 == quad_u1)
                if is_full_quad:
                    for r_loc in range(16):
                        row = row_base + r_loc
                        if row < out_features:
                            y_out[:, row] = cta_sum[r_loc, :m_rows] * svh[row] + residual[:, row]
                            write_count[row] += 1
                else:
                    first_cta = (num_ctas * (quad_u0 + 1) - 1) // total_units
                    last_cta = (num_ctas * quad_u1 - 1) // total_units
                    expected_parts = last_cta - first_cta + 1
                    assert expected_parts >= 2
                    for r_loc in range(16):
                        row = row_base + r_loc
                        if row < out_features:
                            base_e = r_loc * m_cap
                            accum_slot[q_idx, base_e : base_e + m_rows] += cta_sum[r_loc, :m_rows]
                    prev = count_slot[q_idx]
                    count_slot[q_idx] = prev + 1
                    is_last = prev == expected_parts - 1
                    if is_last:
                        count_slot[q_idx] = 0
                        for r_loc in range(16):
                            row = row_base + r_loc
                            if row < out_features:
                                base_e = r_loc * m_cap
                                tot = accum_slot[q_idx, base_e : base_e + m_rows].clone()
                                accum_slot[q_idx, base_e : base_e + m_rows] = 0.0
                                y_out[:, row] = tot * svh[row] + residual[:, row]
                                write_count[row] += 1

                u = seg_u1
                q_idx += 1
                quad_u0 = quad_u1

        assert all(all(c == 1 for c in row) for row in covered)
        assert all(wc == 1 for wc in write_count)
        assert all(c == 0 for c in count_slot)
        assert torch.equal(accum_slot, torch.zeros_like(accum_slot))
        assert torch.allclose(y_out, ref_out, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("bits", "subspace_dim", "smem_stride"),
    [
        (4, 64, 34),
        (3, 128, 30),
        (4, 128, 32),
    ],
)
def test_imma_streamk_b4_s64_and_s128_smem_transpose_and_zero_bank_conflicts(
    bits: int, subspace_dim: int, smem_stride: int
):
    """Verify zero SMEM bank conflicts and bit-exact transpose for b4_s64 and s128 Stream-K IMMA."""
    u4_per_tile = 2 * bits
    active_lanes = 4 * u4_per_tile
    n_tile_slots = 8 if subspace_dim == 128 else 4

    # 1. Zero bank conflicts across all active 8-lane quarter-warps for STS.128 and LDS.128.
    quarter_starts = tuple(range(0, active_lanes, 8))
    for w in range(4):
        for q_start in quarter_starts:
            write_banks = [(w * smem_stride + lane) % 8 for lane in range(q_start, q_start + 8)]
            assert len(set(write_banks)) == 8
            read_banks_lo = [
                ((lane // u4_per_tile) * smem_stride + w * u4_per_tile + (lane % u4_per_tile)) % 8
                for lane in range(q_start, q_start + 8)
            ]
            assert len(set(read_banks_lo)) == 8
            if subspace_dim == 128:
                read_banks_hi = [
                    (
                        (lane // u4_per_tile + 4) * smem_stride
                        + w * u4_per_tile
                        + (lane % u4_per_tile)
                    )
                    % 8
                    for lane in range(q_start, q_start + 8)
                ]
                assert len(set(read_banks_hi)) == 8

    # 2. Bit-exact transpose equivalence across full 4-group units and partial K-group tails.
    for n_groups in (1, 2, 3, 4, 7, 10):
        total_blocks = 9 if subspace_dim == 128 else 5
        packed_u4 = [
            [[(blk * 1000 + g * 10 + u) for u in range(u4_per_tile)] for g in range(n_groups)]
            for blk in range(total_blocks)
        ]
        for q_idx in range(2):
            p_base = q_idx * n_tile_slots
            sh_w = [[[0] * smem_stride for _ in range(n_tile_slots)] for _ in range(2)]
            buf_idx = 0
            for g in range(0, n_groups, 4):
                rem = min(4, n_groups - g)
                lim = active_lanes if rem >= 4 else rem * u4_per_tile
                for w in range(4):
                    p_w_lo = min(p_base + w, total_blocks - 1)
                    p_w_hi = min(p_base + 4 + w, total_blocks - 1) if subspace_dim == 128 else 0
                    for lane in range(active_lanes):
                        if lane < lim:
                            grp_off = lane // u4_per_tile
                            u4_off = lane % u4_per_tile
                            sh_w[buf_idx][w][lane] = packed_u4[p_w_lo][g + grp_off][u4_off]
                            if subspace_dim == 128:
                                sh_w[buf_idx][w + 4][lane] = packed_u4[p_w_hi][g + grp_off][u4_off]
                        else:
                            sh_w[buf_idx][w][lane] = 0
                            if subspace_dim == 128:
                                sh_w[buf_idx][w + 4][lane] = 0
                for w in range(4):
                    g_w = g + w
                    if g_w < n_groups:
                        for lane in range(active_lanes):
                            ld_t = lane // u4_per_tile
                            ld_u4 = lane % u4_per_tile
                            got_lo = sh_w[buf_idx][ld_t][w * u4_per_tile + ld_u4]
                            exp_lo = packed_u4[min(p_base + ld_t, total_blocks - 1)][g_w][ld_u4]
                            assert got_lo == exp_lo
                            if subspace_dim == 128:
                                got_hi = sh_w[buf_idx][ld_t + 4][w * u4_per_tile + ld_u4]
                                exp_hi = packed_u4[min(p_base + 4 + ld_t, total_blocks - 1)][g_w][
                                    ld_u4
                                ]
                                assert got_hi == exp_hi
                buf_idx ^= 1

    # 3. Verify coalesced epilogue index mapping e -> (m_loc = e >> 4, r_loc = e & 15) is a bijection
    #    and keeps 16 consecutive threads on 16 contiguous rows for a single m_loc.
    for m_cap in (8, 16):
        pairs = [(e >> 4, e & 15) for e in range(16 * m_cap)]
        assert len(set(pairs)) == 16 * m_cap
        for m_loc in range(m_cap):
            slice_16 = pairs[m_loc * 16 : (m_loc + 1) * 16]
            assert slice_16 == [(m_loc, r) for r in range(16)]


def test_return_x_bias_dispatch_and_fallback(monkeypatch):
    """Verify return_x_bias dispatches to *_xbias when available and falls back cleanly otherwise."""
    calls: list[str] = []

    def fake_rmsnorm(x, res, nw, signs, eps, pad_in, sub_dim, w_off, normed_out):
        del res, nw, signs, eps, pad_in, sub_dim, w_off, normed_out
        calls.append("rmsnorm_3")
        return (
            torch.zeros((2, 128), dtype=torch.int8),
            torch.ones((2, 1), dtype=torch.float32),
            x,
        )

    def fake_rmsnorm_xbias(x, res, nw, signs, eps, pad_in, sub_dim, w_off, normed_out):
        del res, nw, signs, eps, pad_in, sub_dim, w_off, normed_out
        calls.append("rmsnorm_4")
        return (
            torch.zeros((2, 128), dtype=torch.int8),
            torch.ones((2, 1), dtype=torch.float32),
            torch.zeros((2, 2), dtype=torch.int32),
            x,
        )

    def fake_swiglu(gate_up, signs, pad_in, sub_dim):
        del gate_up, signs, pad_in, sub_dim
        calls.append("swiglu_2")
        return (
            torch.zeros((2, 128), dtype=torch.int8),
            torch.ones((2, 1), dtype=torch.float32),
        )

    def fake_swiglu_xbias(gate_up, signs, pad_in, sub_dim):
        del gate_up, signs, pad_in, sub_dim
        calls.append("swiglu_3")
        return (
            torch.zeros((2, 128), dtype=torch.int8),
            torch.ones((2, 1), dtype=torch.float32),
            torch.zeros((2, 2), dtype=torch.int32),
        )

    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    nw = torch.ones((128,), dtype=torch.bfloat16)
    signs = torch.ones((128,), dtype=torch.int8)
    gate_up = torch.zeros((2, 256), dtype=torch.bfloat16)

    # 1. Compiled extension with *_xbias symbols: return_x_bias=True calls 4-tuple/3-tuple ops.
    ext_with_xbias = SimpleNamespace(
        mate_cuda_residual_rmsnorm_fwht_i8=fake_rmsnorm,
        mate_cuda_residual_rmsnorm_fwht_i8_xbias=fake_rmsnorm_xbias,
        mate_cuda_swiglu_packed_fwht_i8=fake_swiglu,
        mate_cuda_swiglu_packed_fwht_i8_xbias=fake_swiglu_xbias,
    )
    monkeypatch.setattr(_ops_gemv, "get_cuda_ext", lambda: ext_with_xbias)

    out_rms_default = _ops_gemv.residual_rmsnorm_fwht_i8(x, None, nw, signs)
    assert len(out_rms_default) == 3
    out_rms_xb = _ops_gemv.residual_rmsnorm_fwht_i8(x, None, nw, signs, return_x_bias=True)
    assert len(out_rms_xb) == 4
    out_sw_default = _ops_gemv.swiglu_packed_fwht_i8(gate_up, signs)
    assert len(out_sw_default) == 2
    out_sw_xb = _ops_gemv.swiglu_packed_fwht_i8(gate_up, signs, return_x_bias=True)
    assert len(out_sw_xb) == 3
    assert calls == ["rmsnorm_3", "rmsnorm_4", "swiglu_2", "swiglu_3"]
    calls.clear()

    # 2. Legacy compiled extension without *_xbias symbols: return_x_bias=True falls back cleanly.
    ext_legacy = SimpleNamespace(
        mate_cuda_residual_rmsnorm_fwht_i8=fake_rmsnorm,
        mate_cuda_swiglu_packed_fwht_i8=fake_swiglu,
    )
    monkeypatch.setattr(_ops_gemv, "get_cuda_ext", lambda: ext_legacy)

    out_rms_fb = _ops_gemv.residual_rmsnorm_fwht_i8(x, None, nw, signs, return_x_bias=True)
    assert len(out_rms_fb) == 3
    out_sw_fb = _ops_gemv.swiglu_packed_fwht_i8(gate_up, signs, return_x_bias=True)
    assert len(out_sw_fb) == 2
    assert calls == ["rmsnorm_3", "swiglu_2"]
