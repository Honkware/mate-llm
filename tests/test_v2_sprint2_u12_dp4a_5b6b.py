from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest
import torch

from mate._trellis_dispatch import _parse_dp4a_bits, quantize_rotated_group_i8
from mate.fast_decode import compute_x_bias_i8
from mate.linear import TrellisLinear
from mate.quantize import dequantize_matrix, quantize_matrix


REPO_ROOT = Path(__file__).resolve().parents[1]
GEMV_V3_CUH = REPO_ROOT / "mate" / "csrc" / "mate_gemv_v3.cuh"
DISPATCH_PY = REPO_ROOT / "mate" / "_trellis_dispatch.py"
HYBRID_DECODE_PY = REPO_ROOT / "mate" / "hybrid_decode.py"
IH4_MULT = 0x165667B1


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals before checking delimiter balance."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif c in ('"', "'"):
            quote = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _funnelshift_r(lo: int, hi: int, shift: int) -> int:
    lo &= 0xFFFFFFFF
    hi &= 0xFFFFFFFF
    if shift == 0:
        return lo
    return (((hi << 32) | lo) >> shift) & 0xFFFFFFFF


def _ih4_dp4a_b_u8(q: int) -> int:
    """Exact mirror of v3_dp4a_u8u8(q * ih4_mult, 0x40404040u, 128u) byte 1."""
    h = (q * IH4_MULT) & 0xFFFFFFFF
    s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
    r = 64 * s + 128
    assert (r >> 16) == 0
    return (r >> 8) & 0xFF


def _b5_unpack_u4_pair_sim(
    tile_u32_4: np.ndarray,
    tile_id: int,
    local: int,
    n_active_tiles: int,
) -> tuple[int, int, int, int, int, int]:
    """Exact mirror of v3_b5_alu_unpack_u4_pair on uint4[0..39] (or tail uint4[0..9])."""
    padded = np.zeros(160, dtype=np.uint32)
    padded[: n_active_tiles * 40] = tile_u32_4[: n_active_tiles * 40]
    u4 = padded.reshape(40, 4)

    def _get_lane_words(tid: int, loc: int) -> tuple[int, int, int, int, int]:
        base = tid * 40 + loc * 5
        u4_0 = base >> 2
        u4_1 = u4_0 + 1
        mod4 = loc & 3
        a = u4[u4_0]
        b = u4[u4_1]
        if mod4 == 0:
            return int(a[0]), int(a[1]), int(a[2]), int(a[3]), int(b[0])
        if mod4 == 1:
            return int(a[1]), int(a[2]), int(a[3]), int(b[0]), int(b[1])
        if mod4 == 2:
            return int(a[2]), int(a[3]), int(b[0]), int(b[1]), int(b[2])
        return int(a[3]), int(b[0]), int(b[1]), int(b[2]), int(b[3])

    w0, w1, w2, w3, w4 = _get_lane_words(tile_id, local)
    prev_local = (local - 1) & 7
    _, _, _, _, prev_w = _get_lane_words(tile_id, prev_local)
    return prev_w, w0, w1, w2, w3, w4


def _b6_unpack_u4_pair_sim(
    tile_u32_4: np.ndarray,
    tile_id: int,
    local: int,
    n_active_tiles: int,
) -> tuple[int, int, int, int, int, int, int]:
    """Exact mirror of v3_b6_alu_unpack_u4_pair on uint4[0..47] (or tail uint4[0..11])."""
    padded = np.zeros(192, dtype=np.uint32)
    padded[: n_active_tiles * 48] = tile_u32_4[: n_active_tiles * 48]
    u4 = padded.reshape(48, 4)

    def _get_lane_words(tid: int, loc: int) -> tuple[int, int, int, int, int, int]:
        u4_a = tid * 12 + (loc >> 1) * 3 + (loc & 1)
        u4_b = u4_a + 1
        a = u4[u4_a]
        b = u4[u4_b]
        if (loc & 1) == 0:
            return int(a[0]), int(a[1]), int(a[2]), int(a[3]), int(b[0]), int(b[1])
        return int(a[2]), int(a[3]), int(b[0]), int(b[1]), int(b[2]), int(b[3])

    w0, w1, w2, w3, w4, w5 = _get_lane_words(tile_id, local)
    prev_local = (local - 1) & 7
    _, _, _, _, _, prev_w = _get_lane_words(tile_id, prev_local)
    return prev_w, w0, w1, w2, w3, w4, w5


def _b5_dot32_sim(
    prev_w: int,
    w0: int,
    w1: int,
    w2: int,
    w3: int,
    w4: int,
    x32: np.ndarray,
) -> int:
    """Exact mirror of v3_b5_alu_dot32 + v3_b5_alu_dot4_win."""
    windows = (
        _funnelshift_r(prev_w, w0, 27),
        _funnelshift_r(w0, w1, 15),
        (w1 >> 3) & 0xFFFFFFFF,
        _funnelshift_r(w1, w2, 23),
        _funnelshift_r(w2, w3, 11),
        _funnelshift_r(w2, w3, 31),
        _funnelshift_r(w3, w4, 19),
        (w4 >> 7) & 0xFFFFFFFF,
    )
    ia = 0
    for grp, win in enumerate(windows):
        for j in range(4):
            q = (win >> (5 * j)) & 0x3FF
            b = _ih4_dp4a_b_u8(q)
            ia += b * int(x32[grp * 4 + j])
    return ia


def _b6_dot32_sim(
    prev_w: int,
    w0: int,
    w1: int,
    w2: int,
    w3: int,
    w4: int,
    w5: int,
    x32: np.ndarray,
) -> int:
    """Exact mirror of v3_b6_alu_dot32 + v3_b6_alu_dot4_win."""
    windows = (
        _funnelshift_r(prev_w, w0, 28),
        _funnelshift_r(w0, w1, 20),
        _funnelshift_r(w1, w2, 12),
        (w2 >> 4) & 0xFFFFFFFF,
        _funnelshift_r(w2, w3, 28),
        _funnelshift_r(w3, w4, 20),
        _funnelshift_r(w4, w5, 12),
        (w5 >> 4) & 0xFFFFFFFF,
    )
    ia = 0
    for grp, win in enumerate(windows):
        for j in range(4):
            q = (win >> (6 * j)) & 0x3FF
            b = _ih4_dp4a_b_u8(q)
            ia += b * int(x32[grp * 4 + j])
    return ia


def _sim_dp4a_gemv_5b6b(
    bits: int,
    packed_u8: np.ndarray,
    tile_scales: np.ndarray,
    lut_f32: np.ndarray,
    x_i8: np.ndarray,
    x_scales: np.ndarray,
    out_features: int,
    padded_in: int,
    subspace_dim: int,
    *,
    x_bias: np.ndarray | None = None,
    svh: np.ndarray | None = None,
    residual: np.ndarray | None = None,
) -> np.ndarray:
    """Exact CPU simulation of trellis_gemv_v3_i8_b5_alu_kernel / b6_alu_kernel."""
    tile_rows = 256 // subspace_dim
    lanes_per_row = subspace_dim // 32
    blocks64_per_group = subspace_dim // 64
    words_per_tile = 8 * bits
    n_groups = padded_in // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    w_scale_mul = 2.0 * float(lut_f32[0])

    packed_u32 = np.frombuffer(np.ascontiguousarray(packed_u8).tobytes(), dtype=np.uint32)
    packed_tiles = packed_u32.reshape(total_blocks, n_groups, words_per_tile)
    scales_2d = tile_scales.reshape(total_blocks, n_groups)

    y = np.zeros(out_features, dtype=np.float32)
    for p in range(total_blocks):
        lane_acc = np.zeros((tile_rows, lanes_per_row), dtype=np.float32)
        g = 0
        # 4-tile vectorized steps
        while g + 3 < n_groups:
            tiles4 = packed_tiles[p, g : g + 4].reshape(-1)
            for tile_id in range(4):
                gi = g + tile_id
                xs = float(x_scales[gi]) * w_scale_mul
                s = float(scales_2d[p, gi]) * xs
                xg = x_i8[gi * subspace_dim : (gi + 1) * subspace_dim]
                for local in range(8):
                    rr = local // lanes_per_row
                    lane_in_row = local & (lanes_per_row - 1)
                    x32 = xg[lane_in_row * 32 : (lane_in_row + 1) * 32]
                    if bits == 5:
                        pw, w0, w1, w2, w3, w4 = _b5_unpack_u4_pair_sim(tiles4, tile_id, local, 4)
                        ia = _b5_dot32_sim(pw, w0, w1, w2, w3, w4, x32)
                    else:
                        pw, w0, w1, w2, w3, w4, w5 = _b6_unpack_u4_pair_sim(tiles4, tile_id, local, 4)
                        ia = _b6_dot32_sim(pw, w0, w1, w2, w3, w4, w5, x32)
                    if x_bias is not None:
                        if (local & 1) == 0:
                            xb = int(x_bias[gi * blocks64_per_group + (lane_in_row >> 1)])
                        else:
                            xb = 0
                    else:
                        xb = -255 * int(x32.astype(np.int32).sum())
                    lane_acc[rr, lane_in_row] += np.float32(float((ia << 1) + xb) * s)
            g += 4
        # Single-tile tail
        while g < n_groups:
            tile1 = packed_tiles[p, g]
            xs = float(x_scales[g]) * w_scale_mul
            s = float(scales_2d[p, g]) * xs
            xg = x_i8[g * subspace_dim : (g + 1) * subspace_dim]
            for local in range(8):
                rr = local // lanes_per_row
                lane_in_row = local & (lanes_per_row - 1)
                x32 = xg[lane_in_row * 32 : (lane_in_row + 1) * 32]
                if bits == 5:
                    pw, w0, w1, w2, w3, w4 = _b5_unpack_u4_pair_sim(tile1, 0, local, 1)
                    ia = _b5_dot32_sim(pw, w0, w1, w2, w3, w4, x32)
                else:
                    pw, w0, w1, w2, w3, w4, w5 = _b6_unpack_u4_pair_sim(tile1, 0, local, 1)
                    ia = _b6_dot32_sim(pw, w0, w1, w2, w3, w4, w5, x32)
                if x_bias is not None:
                    if (local & 1) == 0:
                        xb = int(x_bias[g * blocks64_per_group + (lane_in_row >> 1)])
                    else:
                        xb = 0
                else:
                    xb = -255 * int(x32.astype(np.int32).sum())
                lane_acc[rr, lane_in_row] += np.float32(float((ia << 1) + xb) * s)
            g += 1

        for rr in range(tile_rows):
            r = p * tile_rows + rr
            if r < out_features:
                tot = float(lane_acc[rr].sum())
                if svh is not None:
                    tot *= float(svh[r])
                if residual is not None:
                    tot += float(residual[r])
                y[r] = np.float32(tot)
    return y


def test_split_plane_unpack_5b_and_6b_bit_exact() -> None:
    rng = np.random.default_rng(2026)
    for _ in range(32):
        codes5 = rng.integers(0, 32, size=8, dtype=np.uint32)
        low4_5 = 0
        high1_5 = 0
        for i in range(8):
            low4_5 |= int(codes5[i] & 0xF) << (4 * i)
            high1_5 |= int((codes5[i] >> 4) & 0x1) << i
        rebuilt5 = [
            ((low4_5 >> (4 * i)) & 0xF) | (((high1_5 >> i) & 0x1) << 4)
            for i in range(8)
        ]
        assert rebuilt5 == [int(c) for c in codes5]

        codes6 = rng.integers(0, 64, size=8, dtype=np.uint32)
        low4_6 = 0
        high2_6 = 0
        for i in range(8):
            low4_6 |= int(codes6[i] & 0xF) << (4 * i)
            high2_6 |= int((codes6[i] >> 4) & 0x3) << (2 * i)
        rebuilt6 = [
            ((low4_6 >> (4 * i)) & 0xF) | (((high2_6 >> (2 * i)) & 0x3) << 4)
            for i in range(8)
        ]
        assert rebuilt6 == [int(c) for c in codes6]


@pytest.mark.parametrize("bits", [5, 6])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("n_groups", [1, 3, 4, 7])
def test_dp4a_5b6b_cpu_parity_with_xbias_svh_residual_and_argmax(
    bits: int,
    subspace_dim: int,
    n_groups: int,
) -> None:
    torch.manual_seed(1000 + bits * 100 + subspace_dim + n_groups)
    padded_in = n_groups * subspace_dim
    out_features = 11  # exercises odd tile-row counts and tail rows

    w = torch.randn((out_features, padded_in), dtype=torch.float32) * 0.08
    qm = quantize_matrix(
        w,
        bits=bits,
        trellis_depth=10,
        subspace_dim=subspace_dim,
        seed=17,
        poly_alu=True,
    )
    assert qm.bits == bits
    assert qm.trellis_depth == 10
    assert ((qm.a1 & 0xFFFF) << 16 | (qm.a0 & 0xFFFF)) == IH4_MULT

    x_rot = torch.randn((1, padded_in), dtype=torch.float32)
    x_i8, x_sc = quantize_rotated_group_i8(x_rot, subspace_dim=subspace_dim)
    x_bias = compute_x_bias_i8(x_i8.reshape(-1))

    svh = torch.rand((out_features,), dtype=torch.float32) * 1.5 + 0.25
    residual = torch.randn((out_features,), dtype=torch.float32) * 0.1

    # Dequantize weights using the exact same rotated basis (no inverse FWHT on x_rot).
    x_deq_rot = (
        x_i8.reshape(1, n_groups, subspace_dim).to(torch.float32)
        * x_sc.reshape(1, n_groups, 1)
    ).reshape(padded_in)
    # Build reference using TrellisLinear with input_already_rotated=True? No, dequantize_matrix
    # applies inverse FWHT, so undo FWHT on x_deq_rot OR dequantize directly in rotated domain.
    from mate._hadamard import _fwht_torch_subspace

    x_deq_unrot = _fwht_torch_subspace(
        x_deq_rot.unsqueeze(0), qm.signs_in, subspace_dim, inverse=True
    ).squeeze(0)
    w_deq = dequantize_matrix(qm)
    w_deq_rot = _fwht_torch_subspace(w_deq, qm.signs_in, subspace_dim, inverse=False)
    ref_fp32 = torch.mv(w_deq, x_deq_unrot)

    packed_np = qm.packed.cpu().numpy()
    scales_np = qm.tile_scales.cpu().numpy()
    lut_np = qm.lut_f32.cpu().numpy()
    xi_np = x_i8.reshape(-1).cpu().numpy()
    xs_np = x_sc.reshape(-1).cpu().numpy()
    xb_np = x_bias.cpu().numpy()
    svh_np = svh.cpu().numpy()
    res_np = residual.cpu().numpy()

    # 1. Bit-exact (< 1e-6) verification of every unpacked trellis state q[0..255]
    #    against dequantize_matrix in the rotated basis, plus exact IH4-DP4A weight matrix.
    tile_rows = 256 // subspace_dim
    lanes_per_row = subspace_dim // 32
    words_per_tile = 8 * bits
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    packed_tiles = np.frombuffer(
        np.ascontiguousarray(packed_np).tobytes(), dtype=np.uint32
    ).reshape(total_blocks, n_groups, words_per_tile)
    scales_2d = scales_np.reshape(total_blocks, n_groups)
    lut0 = float(lut_np[0])
    w_rec_exact = torch.zeros((out_features, padded_in), dtype=torch.float32)
    w_rec_dp4a = torch.zeros((out_features, padded_in), dtype=torch.float32)
    for p in range(total_blocks):
        for g in range(n_groups):
            tile = packed_tiles[p, g]
            sc_val = float(scales_2d[p, g])
            for local in range(8):
                rr = local // lanes_per_row
                r = p * tile_rows + rr
                if r >= out_features:
                    continue
                col_base = g * subspace_dim + (local & (lanes_per_row - 1)) * 32
                if bits == 5:
                    pw, w0, w1, w2, w3, w4 = _b5_unpack_u4_pair_sim(tile, 0, local, 1)
                    wins = (
                        _funnelshift_r(pw, w0, 27),
                        _funnelshift_r(w0, w1, 15),
                        (w1 >> 3) & 0xFFFFFFFF,
                        _funnelshift_r(w1, w2, 23),
                        _funnelshift_r(w2, w3, 11),
                        _funnelshift_r(w2, w3, 31),
                        _funnelshift_r(w3, w4, 19),
                        (w4 >> 7) & 0xFFFFFFFF,
                    )
                    stride = 5
                else:
                    pw, w0, w1, w2, w3, w4, w5 = _b6_unpack_u4_pair_sim(tile, 0, local, 1)
                    wins = (
                        _funnelshift_r(pw, w0, 28),
                        _funnelshift_r(w0, w1, 20),
                        _funnelshift_r(w1, w2, 12),
                        (w2 >> 4) & 0xFFFFFFFF,
                        _funnelshift_r(w2, w3, 28),
                        _funnelshift_r(w3, w4, 20),
                        _funnelshift_r(w4, w5, 12),
                        (w5 >> 4) & 0xFFFFFFFF,
                    )
                    stride = 6
                for grp, win in enumerate(wins):
                    for j in range(4):
                        q = (win >> (stride * j)) & 0x3FF
                        h = (q * IH4_MULT) & 0xFFFFFFFF
                        s_sum = (
                            (h & 0xFF)
                            + ((h >> 8) & 0xFF)
                            + ((h >> 16) & 0xFF)
                            + ((h >> 24) & 0xFF)
                        )
                        b_u8 = _ih4_dp4a_b_u8(q)
                        col = col_base + grp * 4 + j
                        w_rec_exact[r, col] = (s_sum - 510) * lut0 * sc_val
                        w_rec_dp4a[r, col] = (4 * b_u8 - 510) * lut0 * sc_val

    torch.testing.assert_close(w_rec_exact, w_deq_rot, atol=1e-6, rtol=1e-6)
    ref_dp4a = torch.mv(w_rec_dp4a, x_deq_rot)
    ref_dp4a_epilogue = ref_dp4a * svh + residual

    # 2. Simulate full 4-tile + tail warp kernels (inline x_bias, cached x_bias, fused svh+residual).
    got_inline = _sim_dp4a_gemv_5b6b(
        bits, packed_np, scales_np, lut_np, xi_np, xs_np,
        out_features, padded_in, subspace_dim,
        x_bias=None, svh=None, residual=None,
    )
    got_cached = _sim_dp4a_gemv_5b6b(
        bits, packed_np, scales_np, lut_np, xi_np, xs_np,
        out_features, padded_in, subspace_dim,
        x_bias=xb_np, svh=None, residual=None,
    )
    got_epilogue = _sim_dp4a_gemv_5b6b(
        bits, packed_np, scales_np, lut_np, xi_np, xs_np,
        out_features, padded_in, subspace_dim,
        x_bias=xb_np, svh=svh_np, residual=res_np,
    )

    torch.testing.assert_close(
        torch.from_numpy(got_cached), torch.from_numpy(got_inline), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        torch.from_numpy(got_cached), ref_dp4a, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        torch.from_numpy(got_epilogue), ref_dp4a_epilogue, atol=1e-5, rtol=1e-5
    )

    # 3. Verify high cosine similarity vs FP32 dequantize_matrix reference & exact argmax match.
    cos = torch.nn.functional.cosine_similarity(
        torch.from_numpy(got_cached).unsqueeze(0), ref_fp32.unsqueeze(0)
    ).item()
    assert cos > 0.998, f"Unexpectedly low cosine similarity: {cos}"
    assert int(np.argmax(got_cached)) == int(torch.argmax(ref_dp4a).item())
    assert int(np.argmax(got_epilogue)) == int(torch.argmax(ref_dp4a_epilogue).item())


def test_python_dp4a_dispatch_bits_5_and_6() -> None:
    assert _parse_dp4a_bits("1") == frozenset((2, 3, 4, 5, 6))
    assert _parse_dp4a_bits("all") == frozenset((2, 3, 4, 5, 6))
    assert _parse_dp4a_bits("234") == frozenset((2, 3, 4))
    assert _parse_dp4a_bits("23") == frozenset((2, 3))
    assert _parse_dp4a_bits("2") == frozenset((2,))
    assert _parse_dp4a_bits("5") == frozenset((5,))
    assert _parse_dp4a_bits("6") == frozenset((6,))
    assert _parse_dp4a_bits("2,3,5,6") == frozenset((2, 3, 5, 6))
    assert _parse_dp4a_bits("0") == frozenset()

    torch.manual_seed(42)
    w = torch.randn((8, 64), dtype=torch.float32) * 0.05
    for bits in (2, 3, 4, 5, 6):
        qm = quantize_matrix(w, bits=bits, trellis_depth=10, subspace_dim=64, seed=7, poly_alu=True)
        lin = TrellisLinear(qm)
        assert lin.uses_dp4a_i8(torch.bfloat16) is True
        assert lin.uses_dp4a_i8(torch.float16) is True
        assert lin.uses_dp4a_i8(torch.float32) is False

    qm_l12 = quantize_matrix(w, bits=5, trellis_depth=12, subspace_dim=64, seed=7)
    lin_l12 = TrellisLinear(qm_l12)
    assert lin_l12.uses_dp4a_i8(torch.bfloat16) is False


def test_gemv_v3_cuh_balanced_delimiters() -> None:
    src = GEMV_V3_CUH.read_text(encoding="ascii")
    stripped = _strip_cpp_comments_and_strings(src)
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for ch in stripped:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            assert stack and stack[-1] == pairs[ch], f"Unbalanced delimiter {ch}"
            stack.pop()
    assert not stack, f"Unclosed delimiters: {stack[:8]}"


def test_gemv_v3_cuh_u12_source_contracts() -> None:
    src = GEMV_V3_CUH.read_text(encoding="ascii")

    # Required split-plane & 5b/6b ALU helpers and kernels
    required_symbols = [
        "v3_split_plane_unpack_5b",
        "v3_split_plane_unpack_6b",
        "v3_b5_alu_unpack_u4_pair",
        "v3_b6_alu_unpack_u4_pair",
        "v3_b5_alu_dot4_win",
        "v3_b5_alu_dot32",
        "v3_b6_alu_dot4_win",
        "v3_b6_alu_dot32",
        "trellis_gemv_v3_i8_b5_alu_kernel",
        "trellis_gemv_v3_i8_b6_alu_kernel",
        "trellis_gemv_v3_i8_b5_alu_argmax_kernel",
        "trellis_gemv_v3_i8_b6_alu_argmax_kernel",
        "v3_prefer_b5_alu_carveout_once",
        "v3_prefer_b6_alu_carveout_once",
        "v3_prefer_b5_alu_argmax_carveout_once",
        "v3_prefer_b6_alu_argmax_carveout_once",
    ]
    for sym in required_symbols:
        assert sym in src, f"Missing symbol in mate_gemv_v3.cuh: {sym}"

    # Lifted bits in [2, 6] gates
    assert "trellis_gemv_v3_i8_preq requires L <= 10 and bits in [2, 6]" in src
    assert "trellis_gemv_v3_i8_argmax_preq requires L <= 10 and bits in [2, 6]" in src
    assert "bits < 2 || bits > 6" in src

    # Non-IH4 5b/6b safe fallback to mate_cuda_trellis_gemv_v3 (no 64 KB / 128 KB pair-LUT)
    assert "if ((bits == 5 || bits == 6) && (!ih4_valid || trellis_depth != 10))" in src
    assert "((bits == 4 || bits == 5 || bits == 6) && b4_path == V3B4Mode::ALU)" in src

    # Zero-SMEM carveout attribute set to 0 for all 4 new kernels
    for kname in (
        "trellis_gemv_v3_i8_b5_alu_kernel",
        "trellis_gemv_v3_i8_b6_alu_kernel",
        "trellis_gemv_v3_i8_b5_alu_argmax_kernel",
        "trellis_gemv_v3_i8_b6_alu_argmax_kernel",
    ):
        pat = re.compile(
            rf"{kname}<[^>]+>,\s*cudaFuncAttributePreferredSharedMemoryCarveout,\s*0\)"
        )
        assert pat.search(src), f"Missing carveout=0 attribute for {kname}"

    # Gen-1 Delta Guard #7: no duplicate PDL plumbing definitions
    assert len(re.findall(r"void\s+v3_pdl_wait_dependents\s*\(", src)) == 1
    assert len(re.findall(r"void\s+v3_pdl_trigger_launch_completion\s*\(", src)) == 1

    # hybrid_decode.py argmax gate includes 5 and 6
    hd_src = HYBRID_DECODE_PY.read_text(encoding="ascii")
    assert "lm_lin.bits in (2, 3, 4, 5, 6)" in hd_src
