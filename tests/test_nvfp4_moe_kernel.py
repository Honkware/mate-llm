"""Tests for native NVFP4 and MXFP8 grouped MoE kernels and Inkling split-grid controller."""
from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from mate import cuda_ext
from mate.cuda_ext import (
    _build,
    _ops_moe,
    grouped_moe_mxfp8,
    grouped_moe_mxfp8_ref,
    grouped_moe_nvfp4,
    grouped_moe_nvfp4_ref,
)
from mate.mlx_import import FP4_E2M1_VALUES, dequantize_nvfp4, pack_fp4_e2m1_nibbles
from mate.stream_quant import dequantize_mxfp8


_REPO_ROOT = Path(__file__).resolve().parent.parent
_NVFP4_CUH = _REPO_ROOT / "mate" / "csrc" / "mate_nvfp4_moe.cuh"
_NVFP4_CU = _REPO_ROOT / "mate" / "csrc" / "mate_nvfp4_moe.cu"
_HYPER_CU = _REPO_ROOT / "mate" / "csrc" / "mate_hyper_res.cu"
_KERNELS_CU = _REPO_ROOT / "mate" / "csrc" / "mate_cuda_kernels.cu"
_BUILD_PY = _REPO_ROOT / "mate" / "cuda_ext" / "_build.py"
_OPS_MOE_PY = _REPO_ROOT / "mate" / "cuda_ext" / "_ops_moe.py"
_INIT_PY = _REPO_ROOT / "mate" / "cuda_ext" / "__init__.py"


def _make_nvfp4_weights(
    num_experts: int,
    inter_size: int,
    hidden_size: int,
    seed: int = 0,
    scale_as_fp8: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    g = torch.Generator().manual_seed(seed)
    nib13 = torch.randint(0, 16, (num_experts, 2 * inter_size, hidden_size), generator=g)
    w13_packed = pack_fp4_e2m1_nibbles(nib13)
    # Use positive non-NaN E4M3FN bytes in [0x10, 0x58] (normal positive scales).
    w13_sc_u8 = torch.randint(0x18, 0x48, (num_experts, 2 * inter_size, hidden_size // 16), generator=g, dtype=torch.uint8)
    w13_scale = w13_sc_u8.view(torch.float8_e4m3fn) if scale_as_fp8 else w13_sc_u8
    w13_outer = (0.05 + 0.1 * torch.rand((num_experts,), generator=g, dtype=torch.float32))

    nib2 = torch.randint(0, 16, (num_experts, hidden_size, inter_size), generator=g)
    w2_packed = pack_fp4_e2m1_nibbles(nib2)
    w2_sc_u8 = torch.randint(0x18, 0x48, (num_experts, hidden_size, inter_size // 16), generator=g, dtype=torch.uint8)
    w2_scale = w2_sc_u8.view(torch.float8_e4m3fn) if scale_as_fp8 else w2_sc_u8
    w2_outer = (0.05 + 0.1 * torch.rand((num_experts,), generator=g, dtype=torch.float32))
    return w13_packed, w13_scale, w13_outer, w2_packed, w2_scale, w2_outer


def _make_mxfp8_weights(
    num_experts: int,
    inter_size: int,
    hidden_size: int,
    *,
    scale_2d: bool = True,
    as_fp8_dtype: bool = True,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w13_f = (torch.randn((num_experts, 2 * inter_size, hidden_size), generator=g) * 0.5).clamp(-16.0, 16.0)
    w13_fp8 = w13_f.to(torch.float8_e4m3fn)
    if not as_fp8_dtype:
        w13_fp8 = w13_fp8.view(torch.uint8)

    w2_f = (torch.randn((num_experts, hidden_size, inter_size), generator=g) * 0.5).clamp(-16.0, 16.0)
    w2_fp8 = w2_f.to(torch.float8_e4m3fn)
    if not as_fp8_dtype:
        w2_fp8 = w2_fp8.view(torch.uint8)

    h_sc = math.ceil(hidden_size / 32)
    f_sc = math.ceil(inter_size / 32)
    if scale_2d:
        r13 = math.ceil((2 * inter_size) / 32)
        r2 = math.ceil(hidden_size / 32)
    else:
        r13 = 2 * inter_size
        r2 = hidden_size

    # UE8M0 exponents around 124..129 (scales 2^-3 .. 2^2).
    w13_scale = torch.randint(124, 130, (num_experts, r13, h_sc), generator=g, dtype=torch.uint8)
    w2_scale = torch.randint(124, 130, (num_experts, r2, f_sc), generator=g, dtype=torch.uint8)
    return w13_fp8, w13_scale, w2_fp8, w2_scale


def _independent_act_mul(
    gate: torch.Tensor,
    up: torch.Tensor,
    act_kind: int,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    g = gate.float()
    u = up.float()
    if act_kind == 0:
        return F.silu(g) * u
    if act_kind == 1:
        return F.gelu(g, approximate="tanh") * u
    if act_kind == 2:
        gc = g.clamp(-gate_cap, gate_cap) if gate_cap > 0.0 else g
        uc = u.clamp(-up_cap, up_cap) if up_cap > 0.0 else u
        return F.silu(gc) * uc
    if act_kind == 3:
        gc = (gate_cap * torch.tanh(g / gate_cap)) if gate_cap > 0.0 else g
        uc = (up_cap * torch.tanh(u / up_cap)) if up_cap > 0.0 else u
        return gc * torch.sigmoid(g) * uc
    raise ValueError(f"unexpected act_kind {act_kind}")


# 1. Static CUDA source verification & build wiring checks


def test_cuda_source_ascii_braces_and_symbol_invariants() -> None:
    owned_paths = (
        _NVFP4_CUH,
        _NVFP4_CU,
        _HYPER_CU,
        _KERNELS_CU,
        _BUILD_PY,
        _OPS_MOE_PY,
        _INIT_PY,
        Path(__file__).resolve(),
    )
    for path in owned_paths:
        assert path.is_file(), f"missing owned file: {path}"
        raw = path.read_bytes()
        non_ascii = [(idx, b) for idx, b in enumerate(raw) if b >= 128]
        assert not non_ascii, f"non-ASCII byte in {path}: {non_ascii[:5]}"

    for cuda_path in (_NVFP4_CUH, _NVFP4_CU, _HYPER_CU):
        text = cuda_path.read_text(encoding="ascii")
        stripped = _build._strip_cpp_comments_and_strings(text)
        assert "roundf(" not in stripped, f"found roundf() in {cuda_path}; use rintf()"

        pairs = {"{": "}", "(": ")", "[": "]"}
        closing = set(pairs.values())
        stack: list[tuple[str, int]] = []
        line_no = 1
        for ch in stripped:
            if ch == "\n":
                line_no += 1
            elif ch in pairs:
                stack.append((pairs[ch], line_no))
            elif ch in closing:
                assert stack and stack[-1][0] == ch, f"unbalanced {ch!r} at {cuda_path}:{line_no}"
                stack.pop()
        assert not stack, f"unclosed delimiter {stack[-1]} in {cuda_path}"

    # Verify main kernel translation unit passes built-in syntax checker and registers ops.
    syntax_info = _build.verify_cuda_source_syntax(_KERNELS_CU)
    assert syntax_info["ascii_only"] and syntax_info["balanced_delimiters"]
    kernels_text = _KERNELS_CU.read_text(encoding="ascii")
    assert '#include "mate_nvfp4_moe.cuh"' in kernels_text
    assert "register_nvfp4_moe_ops(m)" in kernels_text

    # Verify _build.py tracks and compiles mate_nvfp4_moe.cu.
    build_text = _BUILD_PY.read_text(encoding="ascii")
    assert '"mate_nvfp4_moe.cu"' in build_text
    assert '"mate_nvfp4_moe.cuh"' in build_text

    # Verify required symbols in mate_nvfp4_moe.cu and sm_120 PTX guards.
    nvfp4_text = _NVFP4_CU.read_text(encoding="ascii")
    for sym in (
        "namespace mate_nvfp4_moe",
        "e2m1_nibble_to_f32",
        "e2m1_nibble_to_bf16_u32",
        "fp8_e4m3fn_to_f32",
        "fp8_e4m3fn_to_bf16_u32",
        "ue8m0_to_f32",
        "group_sort_single_cta_kernel",
        "nvfp4_m1_tile_dot_dual",
        "nvfp4_m1_tile_dot_single",
        "nvfp4_moe_gate_up_m1_kernel",
        "nvfp4_moe_down_reduce_m1_kernel",
        "nvfp4_moe_down_m1_kernel",
        "nvfp4_moe_gate_up_grouped_tc_kernel",
        "nvfp4_moe_down_grouped_tc_kernel",
        "nvfp4_moe_gate_up_grouped_kernel",
        "nvfp4_moe_down_grouped_kernel",
        "mxfp8_moe_gate_up_m1_kernel",
        "mxfp8_moe_down_reduce_m1_kernel",
        "mxfp8_moe_down_m1_kernel",
        "mxfp8_moe_gate_up_grouped_tc_kernel",
        "mxfp8_moe_down_grouped_tc_kernel",
        "mxfp8_moe_gate_up_grouped_kernel",
        "mxfp8_moe_down_grouped_kernel",
        "nvfp4_moe_psr_reduce_kernel",
        "mate_cuda_grouped_moe_nvfp4",
        "mate_cuda_grouped_moe_mxfp8",
        "register_nvfp4_moe_ops",
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "cudaLaunchAttributeProgrammaticStreamSerialization",
        "__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)",
        "__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)",
        "cudaStreamIsCapturing",
    ):
        assert sym in nvfp4_text, f"missing symbol {sym!r} in mate_nvfp4_moe.cu"

    # Verify split-grid Inkling controller kernels in mate_hyper_res.cu have zero fmaf().
    hyper_text = _HYPER_CU.read_text(encoding="ascii")
    for sym in (
        "inkling_ctrl_hist_x_kernel",
        "inkling_ctrl_down_split_kernel",
        "inkling_ctrl_up_split_kernel",
        "inkling_ctrl_epilogue_kernel",
        "inkling_acquire_ctrl_ws",
    ):
        assert sym in hyper_text, f"missing symbol {sym!r} in mate_hyper_res.cu"
    ctrl_start = hyper_text.index("void inkling_ctrl_kernel(")
    ctrl_end = hyper_text.index("static inline torch::Tensor resolve_out_tensor(", ctrl_start)
    ctrl_body = hyper_text[ctrl_start:ctrl_end]
    assert "fmaf(" not in ctrl_body, "Inkling controller kernels must not call fmaf()"

    # Verify exports in mate.cuda_ext.
    for fn_name in (
        "grouped_moe_nvfp4",
        "grouped_moe_nvfp4_ref",
        "grouped_moe_mxfp8",
        "grouped_moe_mxfp8_ref",
    ):
        assert hasattr(cuda_ext, fn_name), f"mate.cuda_ext missing {fn_name}"


# 2. Bit-exact E2M1, FP8 E4M3FN, and UE8M0 decoder formula verification


def test_bit_exact_cuda_e2m1_e4m3fn_and_ue8m0_decoders() -> None:
    # Check all 16 E2M1 nibbles against mate/mlx_import.py FP4_E2M1_VALUES.
    for nib in range(16):
        mag = nib & 7
        twice = (0xC8643210 >> (mag << 2)) & 0xF
        val = float(twice) * 0.5
        if nib & 8:
            val = -val
        assert val == FP4_E2M1_VALUES[nib], f"E2M1 mismatch at nib={nib}"

    # Check all 256 FP8 E4M3FN bytes against PyTorch float8_e4m3fn.
    all_u8 = torch.arange(256, dtype=torch.uint8)
    torch_e4m3 = all_u8.view(torch.float8_e4m3fn).to(torch.float32)
    for u in range(256):
        sign = (u & 0x80) << 24
        exp4 = (u >> 3) & 0x0F
        mant = u & 0x07
        if exp4 == 15 and mant == 7:
            assert math.isnan(float(torch_e4m3[u].item()))
            continue
        if exp4 == 0:
            mag = float(mant) * (1.0 / 512.0)
            decoded = -mag if sign else mag
        else:
            f32_bits = sign | ((exp4 + 120) << 23) | (mant << 20)
            decoded = struct.unpack("<f", struct.pack("<I", f32_bits))[0]
        assert decoded == float(torch_e4m3[u].item()), f"E4M3FN mismatch at u=0x{u:02x}"

    # Check all 16 E2M1 nibbles -> BF16 integer formula matches FP4_E2M1_VALUES bit-for-bit.
    for nib in range(16):
        mag = nib & 7
        sign = (nib & 8) << 12
        body = 0 if mag == 0 else (0x3F00 if mag == 1 else (0x3F00 + (mag << 6)))
        bf16_u16 = sign | body
        decoded = struct.unpack("<f", struct.pack("<I", bf16_u16 << 16))[0]
        assert decoded == FP4_E2M1_VALUES[nib], f"E2M1->BF16 mismatch at nib={nib}"

    # Check all 256 FP8 E4M3FN bytes -> BF16 integer formula matches float8_e4m3fn bit-for-bit.
    for u in range(256):
        sign = (u & 0x80) << 8
        exp4 = (u >> 3) & 0x0F
        mant = u & 0x07
        if exp4 == 15 and mant == 7:
            assert math.isnan(float(torch_e4m3[u].item()))
            continue
        if exp4 == 0:
            if mant == 0:
                bf16_u16 = sign
            else:
                sub = (
                    (0x3C00 | ((mant & 3) << 5))
                    if mant >= 4
                    else (0x3B00 if mant == 1 else (0x3B80 | ((mant & 1) << 6)))
                )
                bf16_u16 = sign | sub
        else:
            bf16_u16 = sign | ((exp4 + 120) << 7) | (mant << 4)
        decoded = struct.unpack("<f", struct.pack("<I", bf16_u16 << 16))[0]
        assert decoded == float(torch_e4m3[u].item()), f"E4M3FN->BF16 mismatch at u=0x{u:02x}"

    # Check all 255 non-NaN UE8M0 scale bytes against torch.ldexp(1.0, u - 127).
    for u in range(255):
        if u == 0:
            f32_bits = 0x00400000
        else:
            f32_bits = u << 23
        decoded = struct.unpack("<f", struct.pack("<I", f32_bits))[0]
        expected = float(torch.ldexp(torch.tensor(1.0, dtype=torch.float32), torch.tensor(u - 127)).item())
        assert decoded == expected, f"UE8M0 mismatch at u={u}"


# 3. NVFP4 MoE numerical parity, shapes, dtypes, and deterministic PSR


@pytest.mark.parametrize("batch_m", [1, 4, 48])
@pytest.mark.parametrize("act_kind", [0, 1, 2, 3])
@pytest.mark.parametrize("scale_as_fp8", [False, True])
def test_grouped_moe_nvfp4_parity_vs_mlx_dequant(
    batch_m: int,
    act_kind: int,
    scale_as_fp8: bool,
) -> None:
    torch.manual_seed(100 + batch_m * 7 + act_kind)
    num_experts, top_k, hidden_size, inter_size = 8, 3, 64, 48
    x = torch.randn((batch_m, hidden_size), dtype=torch.float32) * 0.4
    logits = torch.randn((batch_m, num_experts), dtype=torch.float32)
    _, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(torch.randn((batch_m, top_k), dtype=torch.float32), dim=-1)

    w13_p, w13_s, w13_os, w2_p, w2_s, w2_os = _make_nvfp4_weights(
        num_experts, inter_size, hidden_size, seed=200 + act_kind, scale_as_fp8=scale_as_fp8
    )

    gate_cap = 4.0 if act_kind >= 2 else 0.0
    up_cap = 12.0 if act_kind >= 2 else 0.0

    y = grouped_moe_nvfp4(
        x,
        topk_ids.to(torch.int64 if batch_m == 4 else torch.int32),
        topk_weights,
        w13_p,
        w13_s,
        w13_os,
        w2_p,
        w2_s,
        w2_os,
        act_kind=act_kind,
        gate_cap=gate_cap,
        up_cap=up_cap,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )

    # Independent reference using mate.mlx_import.dequantize_nvfp4.
    w13_f32 = dequantize_nvfp4(w13_p, w13_s, w13_os)
    w2_f32 = dequantize_nvfp4(w2_p, w2_s, w2_os)
    y_ref = torch.zeros((batch_m, hidden_size), dtype=torch.float32)
    for m in range(batch_m):
        pairs = sorted((int(topk_ids[m, k].item()), k) for k in range(top_k))
        acc = torch.zeros((hidden_size,), dtype=torch.float32)
        for eid, k in pairs:
            gu = F.linear(x[m : m + 1], w13_f32[eid])
            mid = _independent_act_mul(gu[:, :inter_size], gu[:, inter_size:], act_kind, gate_cap, up_cap)
            dn = F.linear(mid, w2_f32[eid]).squeeze(0)
            acc = acc + dn * float(topk_weights[m, k].item())
        y_ref[m] = acc

    assert y.shape == (batch_m, hidden_size)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, y_ref, rtol=1e-5, atol=1e-5)


def test_grouped_moe_nvfp4_psr_permutation_invariance_and_edge_cases() -> None:
    torch.manual_seed(303)
    batch_m, num_experts, top_k, hidden_size, inter_size = 5, 10, 4, 48, 32
    x = torch.randn((batch_m, hidden_size), dtype=torch.bfloat16)
    topk_ids = torch.tensor(
        [
            [7, 2, 9, 0],
            [3, 1, 8, 5],
            [6, 4, 2, 1],
            [9, 8, 7, 6],
            [0, -1, 5, 99],  # includes out-of-range and negative skipped IDs
        ],
        dtype=torch.int32,
    )
    topk_weights = torch.rand((batch_m, top_k), dtype=torch.float32)
    w13_p, w13_s, w13_os, w2_p, w2_s, w2_os = _make_nvfp4_weights(
        num_experts, inter_size, hidden_size, seed=304
    )

    y1 = grouped_moe_nvfp4(
        x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
    )
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    y2 = grouped_moe_nvfp4(
        x, topk_ids[:, perm], topk_weights[:, perm], w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
    )
    assert torch.equal(y1, y2), "deterministic_psr must be bit-identical under slot permutation"

    # 3D [B, S, H] input preserves shape and default out_dtype matches x.dtype.
    x_3d = x.reshape(1, batch_m, hidden_size)
    y_3d = grouped_moe_nvfp4(
        x_3d, topk_ids.reshape(1, batch_m, top_k), topk_weights.reshape(1, batch_m, top_k),
        w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
    )
    assert y_3d.shape == (1, batch_m, hidden_size)
    assert y_3d.dtype == torch.bfloat16

    # Empty batch returns zero-row tensor cleanly.
    y_empty = grouped_moe_nvfp4(
        torch.empty((0, hidden_size), dtype=torch.float16),
        torch.empty((0, top_k), dtype=torch.int32),
        torch.empty((0, top_k), dtype=torch.float32),
        w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
    )
    assert y_empty.shape == (0, hidden_size) and y_empty.dtype == torch.float16


# 4. MXFP8 MoE numerical parity (both 2D [32,32] and 1D [1,32] UE8M0 scales)


@pytest.mark.parametrize("scale_2d", [True, False])
@pytest.mark.parametrize("batch_m", [1, 4, 48])
@pytest.mark.parametrize("act_kind", [0, 1, 2, 3])
def test_grouped_moe_mxfp8_parity_2d_and_1d_scales(
    scale_2d: bool,
    batch_m: int,
    act_kind: int,
) -> None:
    torch.manual_seed(400 + batch_m * 11 + act_kind + (100 if scale_2d else 0))
    num_experts, top_k = 8, 3
    hidden_size, inter_size = (96, 64) if scale_2d else (50, 40)
    x = torch.randn((batch_m, hidden_size), dtype=torch.float32) * 0.35
    logits = torch.randn((batch_m, num_experts), dtype=torch.float32)
    _, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(torch.randn((batch_m, top_k), dtype=torch.float32), dim=-1)

    w13_fp8, w13_scale, w2_fp8, w2_scale = _make_mxfp8_weights(
        num_experts,
        inter_size,
        hidden_size,
        scale_2d=scale_2d,
        as_fp8_dtype=scale_2d,
        seed=500 + act_kind,
    )
    gate_cap = 4.0 if act_kind >= 2 else 0.0
    up_cap = 20.0 if act_kind >= 2 else 0.0

    y = grouped_moe_mxfp8(
        x,
        topk_ids,
        topk_weights,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        act_kind=act_kind,
        gate_cap=gate_cap,
        up_cap=up_cap,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )

    # Independent dequantization reference.
    if not scale_2d:
        w13_f32 = dequantize_mxfp8(w13_fp8, w13_scale, block_size=32)
        w2_f32 = dequantize_mxfp8(w2_fp8, w2_scale, block_size=32)
    else:
        w13_raw = (
            w13_fp8.to(torch.float32)
            if w13_fp8.dtype == torch.float8_e4m3fn
            else w13_fp8.view(torch.float8_e4m3fn).to(torch.float32)
        )
        w2_raw = (
            w2_fp8.to(torch.float32)
            if w2_fp8.dtype == torch.float8_e4m3fn
            else w2_fp8.view(torch.float8_e4m3fn).to(torch.float32)
        )
        sc13 = torch.ldexp(torch.ones_like(w13_scale, dtype=torch.float32), w13_scale.to(torch.int32) - 127)
        sc2 = torch.ldexp(torch.ones_like(w2_scale, dtype=torch.float32), w2_scale.to(torch.int32) - 127)
        w13_f32 = w13_raw * sc13.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2)[
            :, : 2 * inter_size, :hidden_size
        ]
        w2_f32 = w2_raw * sc2.repeat_interleave(32, dim=1).repeat_interleave(32, dim=2)[
            :, :hidden_size, :inter_size
        ]

    y_ref = torch.zeros((batch_m, hidden_size), dtype=torch.float32)
    for m in range(batch_m):
        pairs = sorted((int(topk_ids[m, k].item()), k) for k in range(top_k))
        acc = torch.zeros((hidden_size,), dtype=torch.float32)
        for eid, k in pairs:
            gu = F.linear(x[m : m + 1], w13_f32[eid])
            mid = _independent_act_mul(gu[:, :inter_size], gu[:, inter_size:], act_kind, gate_cap, up_cap)
            dn = F.linear(mid, w2_f32[eid]).squeeze(0)
            acc = acc + dn * float(topk_weights[m, k].item())
        y_ref[m] = acc

    assert y.shape == (batch_m, hidden_size)
    torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-4)


def test_grouped_moe_mxfp8_psr_permutation_invariance() -> None:
    torch.manual_seed(601)
    batch_m, num_experts, top_k, hidden_size, inter_size = 4, 8, 4, 64, 64
    x = torch.randn((batch_m, hidden_size), dtype=torch.bfloat16)
    topk_ids = torch.tensor(
        [[6, 1, 4, 2], [7, 0, 5, 3], [2, 6, 1, 0], [5, 3, 7, 4]], dtype=torch.int32
    )
    topk_weights = torch.rand((batch_m, top_k), dtype=torch.float32)
    w13_fp8, w13_scale, w2_fp8, w2_scale = _make_mxfp8_weights(
        num_experts, inter_size, hidden_size, scale_2d=True, seed=602
    )

    y1 = grouped_moe_mxfp8(
        x, topk_ids, topk_weights, w13_fp8, w13_scale, w2_fp8, w2_scale,
        act_kind=2, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
    )
    perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    y2 = grouped_moe_mxfp8(
        x, topk_ids[:, perm], topk_weights[:, perm], w13_fp8, w13_scale, w2_fp8, w2_scale,
        act_kind=2, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
    )
    assert torch.equal(y1, y2)


# 5. FakeTensorMode custom_op tracing


def test_fake_tensor_custom_ops_nvfp4_and_mxfp8() -> None:
    batch_m, num_experts, top_k, hidden_size, inter_size = 4, 8, 2, 128, 64
    with FakeTensorMode():
        fx = torch.empty((batch_m, hidden_size), dtype=torch.bfloat16)
        fids = torch.empty((batch_m, top_k), dtype=torch.int32)
        fw = torch.empty((batch_m, top_k), dtype=torch.float32)

        fw13_p = torch.empty((num_experts, 2 * inter_size, hidden_size // 2), dtype=torch.uint8)
        fw13_s = torch.empty((num_experts, 2 * inter_size, hidden_size // 16), dtype=torch.uint8)
        fw13_os = torch.empty((num_experts,), dtype=torch.float32)
        fw2_p = torch.empty((num_experts, hidden_size, inter_size // 2), dtype=torch.uint8)
        fw2_s = torch.empty((num_experts, hidden_size, inter_size // 16), dtype=torch.uint8)
        fw2_os = torch.empty((num_experts,), dtype=torch.float32)

        out_nvfp4 = torch.ops.mate.grouped_moe_nvfp4(
            fx, fids, fw, fw13_p, fw13_s, fw13_os, fw2_p, fw2_s, fw2_os,
            0, 0.0, 0.0, 2, True,
        )
        assert out_nvfp4.shape == (batch_m, hidden_size)
        assert out_nvfp4.dtype == torch.bfloat16

        fm13 = torch.empty((num_experts, 2 * inter_size, hidden_size), dtype=torch.uint8)
        fm13_s = torch.empty((num_experts, (2 * inter_size + 31) // 32, hidden_size // 32), dtype=torch.uint8)
        fm2 = torch.empty((num_experts, hidden_size, inter_size), dtype=torch.uint8)
        fm2_s = torch.empty((num_experts, hidden_size // 32, inter_size // 32), dtype=torch.uint8)
        out_mxfp8 = torch.ops.mate.grouped_moe_mxfp8(
            fx, fids, fw, fm13, fm13_s, fm2, fm2_s,
            3, 4.0, 25.0, 0, True,
        )
        assert out_mxfp8.shape == (batch_m, hidden_size)
        assert out_mxfp8.dtype == torch.float32


def _mean_rel_error(actual: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.abs().mean().item()
    return (actual - ref).abs().mean().item() / max(denom, 1e-6)


def test_grouped_moe_ref_bf16_mid_option_cpu() -> None:
    torch.manual_seed(707)
    batch_m, num_experts, top_k, hidden_size, inter_size = 4, 8, 3, 64, 48
    x = torch.randn((batch_m, hidden_size), dtype=torch.bfloat16) * 0.4
    logits = torch.randn((batch_m, num_experts), dtype=torch.float32)
    _, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    topk_weights = torch.softmax(torch.randn((batch_m, top_k), dtype=torch.float32), dim=-1)

    w13_p, w13_s, w13_os, w2_p, w2_s, w2_os = _make_nvfp4_weights(
        num_experts, inter_size, hidden_size, seed=708, scale_as_fp8=True
    )
    y_default = grouped_moe_nvfp4_ref(
        x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
    )
    y_fp32 = grouped_moe_nvfp4_ref(
        x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
        bf16_mid=False,
    )
    y_bf16 = grouped_moe_nvfp4_ref(
        x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
        bf16_mid=True,
    )
    assert torch.equal(y_default, y_fp32)
    assert _mean_rel_error(y_bf16, y_fp32) < 5e-3

    m13, m13_s, m2, m2_s = _make_mxfp8_weights(
        num_experts, inter_size, hidden_size, scale_2d=True, seed=709
    )
    ym_default = grouped_moe_mxfp8_ref(
        x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
    )
    ym_fp32 = grouped_moe_mxfp8_ref(
        x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
        bf16_mid=False,
    )
    ym_bf16 = grouped_moe_mxfp8_ref(
        x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32, deterministic_psr=True,
        bf16_mid=True,
    )
    assert torch.equal(ym_default, ym_fp32)
    assert _mean_rel_error(ym_bf16, ym_fp32) < 5e-3


# 6. Optional CUDA GPU parity tests (Blackwell sm_120a / Ada sm_89)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _build.is_available()),
    reason="requires CUDA GPU and compiled mate CUDA extension",
)
@pytest.mark.parametrize("batch_m", [1, 4, 48, 64, 256])
@pytest.mark.parametrize("act_kind", [0, 1, 2, 3])
def test_cuda_grouped_moe_nvfp4_and_mxfp8_gpu_parity(batch_m: int, act_kind: int) -> None:
    torch.manual_seed(900 + batch_m + act_kind)
    dev = torch.device("cuda")
    num_experts, top_k, hidden_size, inter_size = 16, 4, 256, 128

    x = torch.randn((batch_m, hidden_size), device=dev, dtype=torch.bfloat16) * 0.4
    logits = torch.randn((batch_m, num_experts), device=dev, dtype=torch.float32)
    _, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    topk_weights = torch.softmax(torch.randn((batch_m, top_k), device=dev, dtype=torch.float32), dim=-1)
    gate_cap = 4.0 if act_kind >= 2 else 0.0
    up_cap = 25.0 if act_kind >= 2 else 0.0

    # NVFP4 parity
    w13_p, w13_s, w13_os, w2_p, w2_s, w2_os = _make_nvfp4_weights(
        num_experts, inter_size, hidden_size, seed=910 + act_kind, scale_as_fp8=True
    )
    w13_p, w13_s, w13_os = w13_p.to(dev), w13_s.to(dev), w13_os.to(dev)
    w2_p, w2_s, w2_os = w2_p.to(dev), w2_s.to(dev), w2_os.to(dev)

    y_cu = grouped_moe_nvfp4(
        x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=act_kind, gate_cap=gate_cap, up_cap=up_cap, out_dtype=torch.float32,
        deterministic_psr=True,
    )
    y_ref = grouped_moe_nvfp4_ref(
        x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=act_kind, gate_cap=gate_cap, up_cap=up_cap, out_dtype=torch.float32,
        deterministic_psr=True,
        bf16_mid=False,
    )
    if batch_m <= 8:
        assert (y_cu - y_ref).abs().max().item() < 5e-4
    else:
        y_ref_bf16 = grouped_moe_nvfp4_ref(
            x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
            act_kind=act_kind, gate_cap=gate_cap, up_cap=up_cap, out_dtype=torch.float32,
            deterministic_psr=True,
            bf16_mid=True,
        )
        torch.testing.assert_close(y_cu, y_ref_bf16, rtol=1e-2, atol=1.5e-1)
        assert _mean_rel_error(y_cu, y_ref) < 5e-3

    # MXFP8 2D [32,32] parity
    m13, m13_s, m2, m2_s = _make_mxfp8_weights(
        num_experts, inter_size, hidden_size, scale_2d=True, seed=920 + act_kind
    )
    m13, m13_s, m2, m2_s = m13.to(dev), m13_s.to(dev), m2.to(dev), m2_s.to(dev)
    ym_cu = grouped_moe_mxfp8(
        x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
        act_kind=act_kind, gate_cap=gate_cap, up_cap=up_cap, out_dtype=torch.float32,
        deterministic_psr=True,
    )
    ym_ref = grouped_moe_mxfp8_ref(
        x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
        act_kind=act_kind, gate_cap=gate_cap, up_cap=up_cap, out_dtype=torch.float32,
        deterministic_psr=True,
        bf16_mid=False,
    )
    if batch_m <= 8:
        assert (ym_cu - ym_ref).abs().max().item() < 5e-4
    else:
        ym_ref_bf16 = grouped_moe_mxfp8_ref(
            x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
            act_kind=act_kind, gate_cap=gate_cap, up_cap=up_cap, out_dtype=torch.float32,
            deterministic_psr=True,
            bf16_mid=True,
        )
        torch.testing.assert_close(ym_cu, ym_ref_bf16, rtol=2e-2, atol=1.0)
        assert _mean_rel_error(ym_cu, ym_ref_bf16) < 1e-3
        assert _mean_rel_error(ym_cu, ym_ref) < 5e-3


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _build.is_available()),
    reason="requires CUDA GPU and compiled mate CUDA extension",
)
@pytest.mark.parametrize("batch_m", [1, 4, 48, 64, 256])
def test_cuda_inkling_shape_nvfp4_and_mxfp8_gpu_parity(batch_m: int) -> None:
    # Exact Inkling-2-Mini MoE dimensions: H=2304 (2*1024+256), F=1152 (1024+128), E=128, top_k=8.
    torch.manual_seed(1200 + batch_m)
    dev = torch.device("cuda")
    num_experts, top_k, hidden_size, inter_size = 128, 8, 2304, 1152

    x = torch.randn((batch_m, hidden_size), device=dev, dtype=torch.bfloat16) * 0.25
    logits = torch.randn((batch_m, num_experts), device=dev, dtype=torch.float32)
    _, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    topk_weights = torch.softmax(torch.randn((batch_m, top_k), device=dev, dtype=torch.float32), dim=-1)

    # NVFP4 parity (exercises zero-idle-lane 256/128 remainders + fused down_reduce_m1 + TC grouped)
    w13_p, w13_s, w13_os, w2_p, w2_s, w2_os = _make_nvfp4_weights(
        num_experts, inter_size, hidden_size, seed=1210, scale_as_fp8=True
    )
    w13_p, w13_s, w13_os = w13_p.to(dev), w13_s.to(dev), w13_os.to(dev)
    w2_p, w2_s, w2_os = w2_p.to(dev), w2_s.to(dev), w2_os.to(dev)

    y_cu = grouped_moe_nvfp4(
        x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
        deterministic_psr=True,
    )
    y_ref = grouped_moe_nvfp4_ref(
        x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
        deterministic_psr=True,
        bf16_mid=False,
    )
    if batch_m <= 8:
        assert (y_cu - y_ref).abs().max().item() < 5e-4
        if batch_m == 1:
            perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], device=dev, dtype=torch.long)
            y_perm = grouped_moe_nvfp4(
                x, topk_ids[:, perm], topk_weights[:, perm],
                w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
                act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
                deterministic_psr=True,
            )
            assert torch.equal(y_cu, y_perm), "M=1 fused down_reduce must be bit-identical under permutation"
    else:
        y_ref_bf16 = grouped_moe_nvfp4_ref(
            x, topk_ids, topk_weights, w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
            act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
            deterministic_psr=True,
            bf16_mid=True,
        )
        torch.testing.assert_close(y_cu, y_ref_bf16, rtol=1e-2, atol=1.5e-1)
        assert _mean_rel_error(y_cu, y_ref) < 5e-3

    # MXFP8 2D [32,32] parity on Inkling dimensions
    m13, m13_s, m2, m2_s = _make_mxfp8_weights(
        num_experts, inter_size, hidden_size, scale_2d=True, seed=1220
    )
    m13, m13_s, m2, m2_s = m13.to(dev), m13_s.to(dev), m2.to(dev), m2_s.to(dev)
    ym_cu = grouped_moe_mxfp8(
        x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
        deterministic_psr=True,
    )
    ym_ref = grouped_moe_mxfp8_ref(
        x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
        deterministic_psr=True,
        bf16_mid=False,
    )
    if batch_m <= 8:
        assert (ym_cu - ym_ref).abs().max().item() < 5e-4
    else:
        ym_ref_bf16 = grouped_moe_mxfp8_ref(
            x, topk_ids, topk_weights, m13, m13_s, m2, m2_s,
            act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
            deterministic_psr=True,
            bf16_mid=True,
        )
        torch.testing.assert_close(ym_cu, ym_ref_bf16, rtol=2e-2, atol=1.0)
        assert _mean_rel_error(ym_cu, ym_ref_bf16) < 1e-3
        assert _mean_rel_error(ym_cu, ym_ref) < 5e-3


# 7. SWAR decode, SMEM swizzle, and M=1 vs grouped n_tile bit-exact parity


def _f16x2_exact_to_bf16x2_swar_py(h2_bits: int) -> int:
    sign = h2_bits & 0x80008000
    mag = h2_bits & 0x7FFF7FFF
    nz = (mag + 0x7FFF7FFF) & 0x80008000
    bias = ((nz >> 1) - (nz >> 4)) & 0xFFFFFFFF
    return (sign | (((mag >> 3) + bias) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _sh_x_swz_f4_py(f4_idx: int) -> int:
    return f4_idx ^ ((f4_idx >> 3) & 7)


def _sh_x_swz_u2_py(f4_idx: int) -> int:
    return f4_idx ^ ((f4_idx >> 4) & 15)


def test_swar_f16x2_to_bf16x2_and_smem_swizzle_invariants() -> None:
    nvfp4_text = _NVFP4_CU.read_text(encoding="ascii")
    for sym in (
        "M1_GU_THREADS",
        "M1_GU_ROWS_PER_CTA",
        "M1_DOWN_THREADS",
        "M1_DOWN_ROWS_PER_CTA",
        "NVFP4_SMALL_M_GU_THREADS",
        "NVFP4_SMALL_M_GU_ROWS_PER_CTA",
        "TC_ROWS_PER_CTA",
        "TC_K_TILE",
        "TC_NVFP4_PERSIST_CTAS_PER_SM",
        "f16x2_exact_to_bf16x2_swar",
        "e2m1_byte_to_bf16x2",
        "issue_nvfp4_tail128_raw",
        "finish_nvfp4_tail128",
        "ldmatrix_x2_b16",
        "ldmatrix_x4_b16",
        "sh_x_swz_f4",
        "sh_x_swz_u2",
        "load_x_tile_swz_smem",
        "load_x_tile_swz_u2_smem",
        "nvfp4_grouped_smem_dot_dual",
        "prefetch_nvfp4_w_tile_regs",
        "mma_nvfp4_regs_warp_nt",
    ):
        assert sym in nvfp4_text, f"missing expected symbol {sym!r} in mate_nvfp4_moe.cu"

    # Exhaustively verify SWAR FP16->BF16 and direct BF16->FP32 bit unpack on all 256 E2M1 pairs.
    e2m1_vals = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32)
    e2m1_f32_bits = e2m1_vals.view(torch.int32).tolist()
    e2m1_f16 = e2m1_vals.to(torch.float16).view(torch.uint16).tolist()
    e2m1_bf16 = e2m1_vals.to(torch.bfloat16).view(torch.uint16).tolist()
    for lo in range(16):
        for hi in range(16):
            h2 = e2m1_f16[lo] | (e2m1_f16[hi] << 16)
            expected = e2m1_bf16[lo] | (e2m1_bf16[hi] << 16)
            bf2 = _f16x2_exact_to_bf16x2_swar_py(h2)
            assert bf2 == expected
            assert ((bf2 << 16) & 0xFFFFFFFF) == (e2m1_f32_bits[lo] & 0xFFFFFFFF)
            assert (bf2 & 0xFFFF0000) == (e2m1_f32_bits[hi] & 0xFFFFFFFF)

    # Exhaustively verify SWAR FP16->BF16 and FP32 bit unpack on FP8 E4M3FN bytes (NaN masked to +0.0).
    all_u8 = torch.arange(256, dtype=torch.uint8)
    clean_u8 = torch.where((all_u8 & 0x7F) == 0x7F, torch.zeros_like(all_u8), all_u8)
    fp8_f32 = clean_u8.view(torch.float8_e4m3fn).to(torch.float32)
    fp8_f32_bits = fp8_f32.view(torch.int32).tolist()
    fp8_f16 = fp8_f32.to(torch.float16).view(torch.uint16).tolist()
    fp8_bf16 = fp8_f32.to(torch.bfloat16).view(torch.uint16).tolist()
    for i in range(256):
        j = (i * 37 + 13) & 0xFF
        h2 = fp8_f16[i] | (fp8_f16[j] << 16)
        expected = fp8_bf16[i] | (fp8_bf16[j] << 16)
        bf2 = _f16x2_exact_to_bf16x2_swar_py(h2)
        assert bf2 == expected
        assert ((bf2 << 16) & 0xFFFFFFFF) == (fp8_f32_bits[i] & 0xFFFFFFFF)
        assert (bf2 & 0xFFFF0000) == (fp8_f32_bits[j] & 0xFFFFFFFF)

    # Verify sh_x_swz_f4 is a bijection on [0..255] with zero bank conflicts across quarter-warps.
    mapped_f4 = [_sh_x_swz_f4_py(i) for i in range(256)]
    assert sorted(mapped_f4) == list(range(256))
    for stride_f4 in (8, 4, 2, 1):
        for k_off in range(stride_f4):
            for qw in range(4):
                banks = set()
                for lane in range(qw * 8, (qw + 1) * 8):
                    idx = _sh_x_swz_f4_py(lane * stride_f4 + k_off)
                    banks.add((idx * 4) & 31)
                assert len(banks) == 8, f"float4 SMEM bank conflict at stride_f4={stride_f4} qw={qw}"

    # Verify sh_x_swz_u2 is a bijection on [0..255] with zero bank conflicts across half-warps.
    mapped_u2 = [_sh_x_swz_u2_py(i) for i in range(256)]
    assert sorted(mapped_u2) == list(range(256))
    for stride_u2 in (8, 4, 2, 1):
        for k_off in range(stride_u2):
            for hw in range(2):
                banks = set()
                for lane in range(hw * 16, (hw + 1) * 16):
                    idx = _sh_x_swz_u2_py(lane * stride_u2 + k_off)
                    banks.add((idx * 2) & 31)
                assert len(banks) == 16, f"uint2 SMEM bank conflict at stride_u2={stride_u2} hw={hw}"

    # Verify TC sh_x[32][68] stride has zero bank conflicts for ldmatrix_x4 across all 8 K=16 blocks.
    for ks in range(8):
        for phase in range(4):
            unique_addrs_by_bank: dict[int, set[int]] = {}
            for lane in range(phase * 8, (phase + 1) * 8):
                r_x4 = ((lane >> 4) << 3) + (lane & 7)
                c4 = ((lane >> 3) & 1) << 2
                base_u32 = r_x4 * 68 + (ks * 8) + c4
                for sub in range(4):
                    bank = (base_u32 + sub) & 31
                    unique_addrs_by_bank.setdefault(bank, set()).add(base_u32 + sub)
            assert max(len(v) for v in unique_addrs_by_bank.values()) == 1


def test_cpu_bit_exact_m1_vs_grouped_tile_simulation() -> None:
    import ctypes
    import ctypes.util

    libm = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
    c_fmaf = libm.fmaf
    c_fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    c_fmaf.restype = ctypes.c_float

    def f32(x: float) -> float:
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def f32_bits(x: float) -> int:
        return struct.unpack("<I", struct.pack("<f", x))[0]

    def bf16_to_f32(u16: int) -> float:
        return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]

    def fmul_rn(a: float, b: float) -> float:
        return f32(a * b)

    def fadd_rn(a: float, b: float) -> float:
        return f32(a + b)

    def fmaf_rn(a: float, b: float, c: float) -> float:
        return float(c_fmaf(a, b, c))

    e2m1_lut = [f32(v) for v in FP4_E2M1_VALUES]
    all_u8 = torch.arange(256, dtype=torch.uint8)
    clean_u8 = torch.where((all_u8 & 0x7F) == 0x7F, torch.zeros_like(all_u8), all_u8)
    fp8_lut = [f32(v) for v in clean_u8.view(torch.float8_e4m3fn).to(torch.float32).tolist()]

    def dot4(w_u16: int, x4: list[float]) -> float:
        acc = fmul_rn(e2m1_lut[w_u16 & 0xF], x4[0])
        acc = fmaf_rn(e2m1_lut[(w_u16 >> 4) & 0xF], x4[1], acc)
        acc = fmaf_rn(e2m1_lut[(w_u16 >> 8) & 0xF], x4[2], acc)
        acc = fmaf_rn(e2m1_lut[(w_u16 >> 12) & 0xF], x4[3], acc)
        return acc

    def dot8(w_u32: int, x0: list[float], x1: list[float]) -> float:
        acc = fmul_rn(e2m1_lut[w_u32 & 0xF], x0[0])
        acc = fmaf_rn(e2m1_lut[(w_u32 >> 4) & 0xF], x0[1], acc)
        acc = fmaf_rn(e2m1_lut[(w_u32 >> 8) & 0xF], x0[2], acc)
        acc = fmaf_rn(e2m1_lut[(w_u32 >> 12) & 0xF], x0[3], acc)
        acc = fmaf_rn(e2m1_lut[(w_u32 >> 16) & 0xF], x1[0], acc)
        acc = fmaf_rn(e2m1_lut[(w_u32 >> 20) & 0xF], x1[1], acc)
        acc = fmaf_rn(e2m1_lut[(w_u32 >> 24) & 0xF], x1[2], acc)
        acc = fmaf_rn(e2m1_lut[(w_u32 >> 28) & 0xF], x1[3], acc)
        return acc

    def warp_sum(vals: list[float]) -> float:
        cur = list(vals)
        off = 16
        while off >= 1:
            cur = [fadd_rn(cur[i], cur[i ^ off]) for i in range(32)]
            off >>= 1
        return cur[0]

    def rd_u32(buf: bytes, off: int) -> int:
        return int.from_bytes(buf[off : off + 4], "little")

    def rd_u16(buf: bytes, off: int) -> int:
        return int.from_bytes(buf[off : off + 2], "little")

    def sim_tail128_vec(w: bytes, w_off: int, s: bytes, s_off: int) -> tuple[list[int], list[float]]:
        raw_w = [rd_u32(w, w_off + lane * 4) if lane < 16 else 0 for lane in range(32)]
        raw_s = [rd_u16(s, s_off + lane * 2) if lane < 4 else 0 for lane in range(32)]
        vw_out = []
        sc_out = []
        for lane in range(32):
            w_pair = raw_w[lane >> 1]
            vw = (w_pair >> 16) if (lane & 1) else (w_pair & 0xFFFF)
            s_pair = raw_s[lane >> 3]
            s_byte = (s_pair >> 8) if ((lane >> 2) & 1) else (s_pair & 0xFF)
            vw_out.append(vw)
            sc_out.append(fp8_lut[s_byte])
        return vw_out, sc_out

    def sim_m1_row(w: bytes, s: bytes, x: list[float], dim: int, outer_s: float) -> float:
        lanes = [0.0] * 32
        n_full = dim >> 10
        rel = n_full << 10
        for lane in range(32):
            acc = 0.0
            for c in range(n_full):
                col0 = (c << 10) + lane * 32
                bo = col0 >> 1
                so = col0 >> 4
                d0 = fadd_rn(
                    dot8(rd_u32(w, bo), x[col0 : col0 + 4], x[col0 + 4 : col0 + 8]),
                    dot8(rd_u32(w, bo + 4), x[col0 + 8 : col0 + 12], x[col0 + 12 : col0 + 16]),
                )
                acc = fmaf_rn(d0, fp8_lut[s[so]], acc)
                d1 = fadd_rn(
                    dot8(rd_u32(w, bo + 8), x[col0 + 16 : col0 + 20], x[col0 + 20 : col0 + 24]),
                    dot8(rd_u32(w, bo + 12), x[col0 + 24 : col0 + 28], x[col0 + 28 : col0 + 32]),
                )
                acc = fmaf_rn(d1, fp8_lut[s[so + 1]], acc)
            lanes[lane] = acc
        r = rel
        if dim - r >= 512:
            for lane in range(32):
                col = r + lane * 16
                bo = col >> 1
                d0 = fadd_rn(
                    dot8(rd_u32(w, bo), x[col : col + 4], x[col + 4 : col + 8]),
                    dot8(rd_u32(w, bo + 4), x[col + 8 : col + 12], x[col + 12 : col + 16]),
                )
                lanes[lane] = fmaf_rn(d0, fp8_lut[s[col >> 4]], lanes[lane])
            r += 512
        if dim - r >= 256:
            for lane in range(32):
                col = r + lane * 8
                lanes[lane] = fmaf_rn(
                    dot8(rd_u32(w, col >> 1), x[col : col + 4], x[col + 4 : col + 8]),
                    fp8_lut[s[col >> 4]],
                    lanes[lane],
                )
            r += 256
        if dim - r >= 128:
            if (dim & 31) == 0:
                vw_t, sc_t = sim_tail128_vec(w, r >> 1, s, r >> 4)
            else:
                vw_t = [rd_u16(w, (r + lane * 4) >> 1) for lane in range(32)]
                sc_t = [fp8_lut[s[(r + lane * 4) >> 4]] for lane in range(32)]
            for lane in range(32):
                col = r + lane * 4
                lanes[lane] = fmaf_rn(dot4(vw_t[lane], x[col : col + 4]), sc_t[lane], lanes[lane])
            r += 128
        if r < dim:
            for lane in range(32):
                col = r + lane * 4
                if col < dim:
                    lanes[lane] = fmaf_rn(
                        dot4(rd_u16(w, col >> 1), x[col : col + 4]),
                        fp8_lut[s[col >> 4]],
                        lanes[lane],
                    )
        return fmul_rn(warp_sum(lanes), outer_s)

    def sim_grouped_smem_row(
        w: bytes,
        s: bytes,
        xs_bf16: list[list[int]],
        dim: int,
        outer_s: float,
        packed_u2: bool,
    ) -> list[float]:
        n_tile = len(xs_bf16)
        accs = [[0.0] * 32 for _ in range(n_tile)]
        swz_fn = _sh_x_swz_u2_py if packed_u2 else _sh_x_swz_f4_py
        for k_base in range(0, dim, 1024):
            tile_k = min(1024, dim - k_base)
            n_f4 = tile_k >> 2
            sh_x: list[list[list[float]]] = [[[] for _ in range(256)] for _ in range(n_tile)]
            for t in range(n_tile):
                for f4_i in range(n_f4):
                    off = k_base + (f4_i << 2)
                    sh_x[t][swz_fn(f4_i)] = [bf16_to_f32(xs_bf16[t][off + k]) for k in range(4)]
            if tile_k == 1024:
                for lane in range(32):
                    col0 = k_base + lane * 32
                    bo = col0 >> 1
                    so = col0 >> 4
                    w0 = rd_u32(w, bo)
                    w1 = rd_u32(w, bo + 4)
                    w2 = rd_u32(w, bo + 8)
                    w3 = rd_u32(w, bo + 12)
                    s0 = fp8_lut[s[so]]
                    s1 = fp8_lut[s[so + 1]]
                    f4_base = lane * 8
                    idx = [swz_fn(f4_base + k) for k in range(8)]
                    for t in range(n_tile):
                        sx = sh_x[t]
                        d0 = fadd_rn(
                            dot8(w0, sx[idx[0]], sx[idx[1]]),
                            dot8(w1, sx[idx[2]], sx[idx[3]]),
                        )
                        accs[t][lane] = fmaf_rn(d0, s0, accs[t][lane])
                        d1 = fadd_rn(
                            dot8(w2, sx[idx[4]], sx[idx[5]]),
                            dot8(w3, sx[idx[6]], sx[idx[7]]),
                        )
                        accs[t][lane] = fmaf_rn(d1, s1, accs[t][lane])
                continue
            rel = 0
            if tile_k - rel >= 512:
                for lane in range(32):
                    rc = rel + lane * 16
                    col = k_base + rc
                    bo = col >> 1
                    w0, w1 = rd_u32(w, bo), rd_u32(w, bo + 4)
                    sc = fp8_lut[s[col >> 4]]
                    f4_0 = rc >> 2
                    i0, i1, i2, i3 = (swz_fn(f4_0 + k) for k in range(4))
                    for t in range(n_tile):
                        sx = sh_x[t]
                        d0 = fadd_rn(dot8(w0, sx[i0], sx[i1]), dot8(w1, sx[i2], sx[i3]))
                        accs[t][lane] = fmaf_rn(d0, sc, accs[t][lane])
                rel += 512
            if tile_k - rel >= 256:
                for lane in range(32):
                    rc = rel + lane * 8
                    col = k_base + rc
                    w0 = rd_u32(w, col >> 1)
                    sc = fp8_lut[s[col >> 4]]
                    f4_0 = rc >> 2
                    i0, i1 = swz_fn(f4_0), swz_fn(f4_0 + 1)
                    for t in range(n_tile):
                        accs[t][lane] = fmaf_rn(
                            dot8(w0, sh_x[t][i0], sh_x[t][i1]), sc, accs[t][lane]
                        )
                rel += 256
            if tile_k - rel >= 128:
                if (dim & 31) == 0:
                    abs_rel = k_base + rel
                    vw_t, sc_t = sim_tail128_vec(w, abs_rel >> 1, s, abs_rel >> 4)
                else:
                    vw_t = [rd_u16(w, (k_base + rel + lane * 4) >> 1) for lane in range(32)]
                    sc_t = [fp8_lut[s[(k_base + rel + lane * 4) >> 4]] for lane in range(32)]
                for lane in range(32):
                    i0 = swz_fn((rel + lane * 4) >> 2)
                    for t in range(n_tile):
                        accs[t][lane] = fmaf_rn(dot4(vw_t[lane], sh_x[t][i0]), sc_t[lane], accs[t][lane])
                rel += 128
            if rel < tile_k:
                for lane in range(32):
                    rc = rel + lane * 4
                    if rc < tile_k:
                        col = k_base + rc
                        w0 = rd_u16(w, col >> 1)
                        sc = fp8_lut[s[col >> 4]]
                        i0 = swz_fn(rc >> 2)
                        for t in range(n_tile):
                            accs[t][lane] = fmaf_rn(dot4(w0, sh_x[t][i0]), sc, accs[t][lane])
        return [fmul_rn(warp_sum(accs[t]), outer_s) for t in range(n_tile)]

    gen = torch.Generator().manual_seed(2026)

    # 1. Verify coalesced tail128 warp-shuffle matches scalar u16/u8 across all 32 lanes.
    for _ in range(16):
        wt = bytes(torch.randint(0, 256, (64,), generator=gen, dtype=torch.uint8).tolist())
        st = bytes(torch.randint(0, 256, (8,), generator=gen, dtype=torch.uint8).tolist())
        vw_v, sc_v = sim_tail128_vec(wt, 0, st, 0)
        for lane in range(32):
            assert vw_v[lane] == rd_u16(wt, lane * 2)
            assert f32_bits(sc_v[lane]) == f32_bits(fp8_lut[st[lane >> 2]])

    # 2. Verify gate_up M=1 vs grouped (both float4 and compact uint2 SMEM) across n_tile=1,2,3,5,8.
    for dim in (16, 48, 128, 256, 512, 1024, 1152, 2304):
        w_bytes = bytes(torch.randint(0, 256, (dim // 2,), generator=gen, dtype=torch.uint8).tolist())
        s_bytes = bytes(torch.randint(0, 256, (dim // 16,), generator=gen, dtype=torch.uint8).tolist())
        outer_s = f32(0.0625 + 0.01 * (dim % 17))
        xs_bf16 = [
            torch.randn(dim, generator=gen).to(torch.bfloat16).view(torch.uint16).tolist()
            for _ in range(8)
        ]
        xs_f32 = [[bf16_to_f32(u) for u in row] for row in xs_bf16]
        ref = [sim_m1_row(w_bytes, s_bytes, xs_f32[t], dim, outer_s) for t in range(8)]
        for packed_u2 in (False, True):
            for n_tile in (1, 2, 3, 5, 8):
                got = sim_grouped_smem_row(
                    w_bytes, s_bytes, xs_bf16[:n_tile], dim, outer_s, packed_u2=packed_u2
                )
                for t in range(n_tile):
                    assert f32_bits(got[t]) == f32_bits(ref[t]), (
                        f"gate_up bit mismatch dim={dim} packed_u2={packed_u2} n_tile={n_tile} t={t}"
                    )

    # 3. Verify down_reduce_m1 (F=1152 swizzled sh_mid + coalesced tail128 + ascending PSR)
    # matches down_grouped + psr_reduce bit-for-bit, including slot-permutation invariance.
    f_dim = 1152
    top_k = 8
    w2_list = [
        bytes(torch.randint(0, 256, (f_dim // 2,), generator=gen, dtype=torch.uint8).tolist())
        for _ in range(top_k)
    ]
    s2_list = [
        bytes(torch.randint(0, 256, (f_dim // 16,), generator=gen, dtype=torch.uint8).tolist())
        for _ in range(top_k)
    ]
    os2_list = [f32(0.05 + 0.007 * k) for k in range(top_k)]
    mids = [[f32(v) for v in torch.randn(f_dim, generator=gen).tolist()] for _ in range(top_k)]
    topk_ids = [91, 14, 127, 3, 64, 42, 7, 108]
    topk_w = [f32(0.05 + 0.03 * k) for k in range(top_k)]

    def sim_down_m1_1152(ids: list[int], ws: list[float], ms: list[list[float]]) -> float:
        order = sorted(range(top_k), key=lambda k: (ids[k], k))
        y_acc = 0.0
        for k in order:
            slot = topk_ids.index(ids[k])
            w_b, s_b, mid = w2_list[slot], s2_list[slot], ms[k]
            sh_mid = [[] for _ in range(288)]
            for f4_i in range(256):
                sh_mid[_sh_x_swz_f4_py(f4_i)] = mid[f4_i * 4 : f4_i * 4 + 4]
            for t in range(32):
                sh_mid[256 + t] = mid[1024 + t * 4 : 1024 + t * 4 + 4]
            vw_t, sc_t = sim_tail128_vec(w_b, 512, s_b, 64)
            lanes = [0.0] * 32
            for lane in range(32):
                col0 = lane * 32
                bo, so = col0 >> 1, col0 >> 4
                idx = [_sh_x_swz_f4_py(lane * 8 + q) for q in range(8)]
                d0 = fadd_rn(
                    dot8(rd_u32(w_b, bo), sh_mid[idx[0]], sh_mid[idx[1]]),
                    dot8(rd_u32(w_b, bo + 4), sh_mid[idx[2]], sh_mid[idx[3]]),
                )
                acc = fmaf_rn(d0, fp8_lut[s_b[so]], 0.0)
                d1 = fadd_rn(
                    dot8(rd_u32(w_b, bo + 8), sh_mid[idx[4]], sh_mid[idx[5]]),
                    dot8(rd_u32(w_b, bo + 12), sh_mid[idx[6]], sh_mid[idx[7]]),
                )
                acc = fmaf_rn(d1, fp8_lut[s_b[so + 1]], acc)
                lanes[lane] = fmaf_rn(dot4(vw_t[lane], sh_mid[256 + lane]), sc_t[lane], acc)
            part = fmul_rn(warp_sum(lanes), os2_list[slot])
            y_acc = fmaf_rn(ws[k], part, y_acc)
        return y_acc

    job_outs = [sim_m1_row(w2_list[k], s2_list[k], mids[k], f_dim, os2_list[k]) for k in range(top_k)]
    y_grp = 0.0
    for k in sorted(range(top_k), key=lambda idx: (topk_ids[idx], idx)):
        y_grp = fmaf_rn(topk_w[k], job_outs[k], y_grp)
    y_m1 = sim_down_m1_1152(topk_ids, topk_w, mids)
    assert f32_bits(y_m1) == f32_bits(y_grp)

    perm = [5, 2, 7, 0, 4, 1, 6, 3]
    y_perm = sim_down_m1_1152(
        [topk_ids[i] for i in perm], [topk_w[i] for i in perm], [mids[i] for i in perm]
    )
    assert f32_bits(y_m1) == f32_bits(y_perm)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _build.is_available()),
    reason="requires CUDA GPU and compiled mate CUDA extension",
)
@pytest.mark.parametrize(
    "num_experts,top_k,hidden_size,inter_size",
    [
        (16, 4, 384, 256),
        (128, 8, 2304, 1152),
    ],
)
def test_cuda_bit_exact_m1_vs_grouped_n_tiles(
    num_experts: int, top_k: int, hidden_size: int, inter_size: int
) -> None:
    # Force token 0's active experts to collide with 0, 1, 2, 4, and 7 other tokens across
    # batch_m=5 and batch_m=8, exercising n_tile=1, 2, 3, 5, and 8 simultaneously.
    torch.manual_seed(1400 + hidden_size)
    dev = torch.device("cuda")
    batch_m = 8

    x = torch.randn((batch_m, hidden_size), device=dev, dtype=torch.bfloat16) * 0.25
    topk_ids = torch.zeros((batch_m, top_k), device=dev, dtype=torch.int32)
    base_eids = list(range(top_k))
    # Token 0 selects base_eids; remaining tokens selectively collide on slots 0..3 to cover
    # n_tile in {1, 2, 3, 5, 8} across M=5 and M=8.
    topk_ids[0] = torch.tensor(base_eids, device=dev, dtype=torch.int32)
    collision_counts = [1, 2, 3, 5] + [8] * max(0, top_k - 4)
    for m in range(1, batch_m):
        row = []
        for k in range(top_k):
            if m < collision_counts[k]:
                row.append(base_eids[k])
            else:
                row.append((top_k + (m - 1) * top_k + k) % num_experts)
        topk_ids[m] = torch.tensor(row, device=dev, dtype=torch.int32)
    topk_weights = torch.softmax(
        torch.randn((batch_m, top_k), device=dev, dtype=torch.float32), dim=-1
    )

    w13_p, w13_s, w13_os, w2_p, w2_s, w2_os = _make_nvfp4_weights(
        num_experts, inter_size, hidden_size, seed=1410 + hidden_size, scale_as_fp8=True
    )
    w13_p, w13_s, w13_os = w13_p.to(dev), w13_s.to(dev), w13_os.to(dev)
    w2_p, w2_s, w2_os = w2_p.to(dev), w2_s.to(dev), w2_os.to(dev)

    y_m1 = grouped_moe_nvfp4(
        x[:1], topk_ids[:1], topk_weights[:1], w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
        act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
        deterministic_psr=True,
    )
    for m_grp in (2, 3, 5, 8):
        y_grp = grouped_moe_nvfp4(
            x[:m_grp], topk_ids[:m_grp], topk_weights[:m_grp],
            w13_p, w13_s, w13_os, w2_p, w2_s, w2_os,
            act_kind=3, gate_cap=4.0, up_cap=25.0, out_dtype=torch.float32,
            deterministic_psr=True,
        )
        max_diff = (y_m1[0] - y_grp[0]).abs().max().item()
        assert torch.equal(y_m1[0], y_grp[0]), (
            f"M=1 vs M={m_grp} bit-exact parity failed (max_diff={max_diff:.6e})"
        )

