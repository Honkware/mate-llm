"""Unit tests for batched M=2..8 DP4A INT8 GEMV kernel and dispatch routing."""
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
    """Verify CUDA source syntax and presence of batched DP4A symbols (plain ASCII)."""
    verify_cuda_source_syntax()
    src_path = Path(__file__).resolve().parents[1] / "mate" / "csrc" / "mate_gemv_v3.cuh"
    text = src_path.read_text(encoding="ascii")
    assert "trellis_gemv_v3_i8_b3_alu_batched_kernel" in text
    assert "trellis_gemv_v3_i8_b4_alu_batched_kernel" in text
    assert "mate_cuda_trellis_gemv_v3_i8_batched_preq" in text
    assert "dispatch_trellis_gemv_v3_i8_batched" in text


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
    """M=1 -> preq, M=2..8 (3b/4b ALU) -> batched DP4A, M=16 -> T2TC."""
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
    assert calls == [expected_route]
    assert out.shape == (1, m_rows, mod.out_features)
    assert out.dtype == torch.bfloat16
    # svh=2.0 is fused on preq_m1/batched (1.0 + bias 0.5 = 1.5),
    # and applied post-hoc on t2tc (1.0 * 2.0 + bias 0.5 = 2.5).
    expected_val = 2.5 if expected_route == "t2tc" else 1.5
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
