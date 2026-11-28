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
        torch.testing.assert_close(ym_cu, ym_ref_bf16, rtol=1e-2, atol=1.5e-1)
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
        torch.testing.assert_close(ym_cu, ym_ref_bf16, rtol=1e-2, atol=1.5e-1)
        assert _mean_rel_error(ym_cu, ym_ref) < 5e-3
