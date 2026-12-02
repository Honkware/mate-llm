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
    assert "mate_cuda_trellis_gemv_v3_i8_batched_preq" in v3_text
    assert "dispatch_trellis_gemv_v3_i8_batched" in v3_text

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
@pytest.mark.parametrize("m_rows", [2, 4, 8, 12, 16, 17])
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
