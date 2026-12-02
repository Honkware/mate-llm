import math
import re
import struct
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
NVFP4_MOE_CU = REPO_ROOT / "mate" / "csrc" / "mate_nvfp4_moe.cu"

E2M1_TABLE = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def _strip_cpp_comments_and_strings(src: str) -> str:
    pattern = re.compile(
        r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.DOTALL,
    )
    return pattern.sub("", src)


def _check_balanced_delimiters(path: Path) -> None:
    cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for ch in cleaned:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            assert stack and stack[-1] == pairs[ch], f"Unbalanced delimiter {ch!r} in {path.name}"
            stack.pop()
    assert not stack, f"Unclosed delimiters {stack[-5:]} in {path.name}"


def _extract_function_body(src: str, signature_regex: str) -> str:
    m = re.search(signature_regex, src, re.DOTALL)
    assert m is not None, f"Could not find function matching {signature_regex}"
    start = src.find("{", m.end() - 1)
    assert start != -1
    depth = 0
    for idx in range(start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError(f"Unclosed body for {signature_regex}")


# ---------------------------------------------------------------------------
# Reference quantizers matching mate_nvfp4_moe.cu device helpers bit-for-bit
# ---------------------------------------------------------------------------


def _f32_to_u32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", np.float32(v)))[0]


def _u32_to_f32(u: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])


def _f32_to_e2m1_nibble(v: float) -> int:
    sign = 8 if v < 0.0 else 0
    a = abs(float(v))
    if a >= 5.0:
        mag = 7
    elif a > 3.5:
        mag = 6
    elif a >= 2.5:
        mag = 5
    elif a > 1.75:
        mag = 4
    elif a >= 1.25:
        mag = 3
    elif a > 0.75:
        mag = 2
    elif a >= 0.25:
        mag = 1
    else:
        mag = 0
    return sign | mag


def _f32_to_ue4m3(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 448.0:
        return 0x7E
    u = _f32_to_u32(v)
    exp = ((u >> 23) & 0xFF) - 120
    if exp <= 0:
        m = int(round(v * 512.0))
        m = max(0, min(7, m))
        return m
    mant = ((u >> 20) & 7) + ((u >> 19) & 1)
    if mant >= 8:
        mant = 0
        exp += 1
    if exp > 15:
        return 0x7E
    code = (exp << 3) | mant
    return min(code, 0x7E)


def _ue4m3_to_f32(s: int) -> float:
    e = (s >> 3) & 0xF
    m = s & 7
    if e == 0:
        return float(m) * (1.0 / 512.0)
    fbits = ((e + 120) << 23) | (m << 20)
    return _u32_to_f32(fbits)


def _f32_to_ue8m0(amax: float) -> int:
    req = float(amax) * (1.0 / 448.0)
    if req <= 0.0:
        return 127
    u = _f32_to_u32(req)
    mant = u & 0x007FFFFF
    exp = ((u >> 23) & 0xFF) + (1 if mant != 0 else 0)
    return max(1, min(254, exp))


def _ue8m0_to_f32(u: int) -> float:
    if u == 0:
        return _u32_to_f32(0x00400000)
    if u == 255:
        return 0.0
    return _u32_to_f32(u << 23)


def _f32_to_e4m3_byte(v: float) -> int:
    sign = 0x80 if v < 0.0 else 0
    a = abs(float(v))
    if a <= 0.0:
        return sign
    if a >= 448.0:
        return sign | 0x7E
    return sign | _f32_to_ue4m3(a)


def _e4m3_byte_to_f32(u: int) -> float:
    sign = -1.0 if (u & 0x80) else 1.0
    val = _ue4m3_to_f32(u & 0x7F)
    return sign * val


def _silu(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return (x32 / (1.0 + np.exp(-x32))).astype(np.float32)


def _f32_to_bf16_roundtrip(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf16_bits = (u + rounding_bias) >> np.uint32(16)
    return (bf16_bits << np.uint32(16)).view(np.float32)


# ---------------------------------------------------------------------------
# Source-verification, balanced-delimiter, hygiene, and sm_120a invariant tests
# ---------------------------------------------------------------------------


def test_u15_cuda_syntax_and_ascii_hygiene() -> None:
    _check_balanced_delimiters(NVFP4_MOE_CU)
    raw = NVFP4_MOE_CU.read_text(encoding="utf-8")
    assert "\u2014" not in raw, "Em dash found in mate_nvfp4_moe.cu"
    assert raw.isascii(), "Non-ASCII character found in mate_nvfp4_moe.cu"


def test_u15_strict_sm120a_negative_invariants_and_pdl_guard() -> None:
    src = NVFP4_MOE_CU.read_text(encoding="utf-8")
    lower = src.lower()

    # ZERO tolerance for sm_100a-only / Hopper-only / TMA-multicast instructions.
    assert "tcgen05" not in lower, "Forbidden tcgen05 token found in mate_nvfp4_moe.cu"
    assert "wgmma" not in lower, "Forbidden wgmma token found in mate_nvfp4_moe.cu"
    assert re.search(r"\btmem\b", lower) is None, "Forbidden TMEM token found in mate_nvfp4_moe.cu"
    assert "cta_group::2" not in lower, "Forbidden TMA multicast cta_group::2 found"
    assert "multicast" not in lower, "Forbidden TMA multicast token found"

    # Gen-1 Delta Guard #7: do not duplicate existing PDL plumbing.
    assert len(re.findall(r"void\s+nvfp4_pdl_wait_dependents\s*\(", src)) == 1
    assert len(re.findall(r"void\s+nvfp4_pdl_trigger_launch_completion\s*\(", src)) == 1
    assert len(re.findall(r"void\s+nvfp4_launch_pdl\s*\(", src)) == 1
    assert len(re.findall(r"bool\s+nvfp4_use_pdl\s*\(", src)) == 1


def test_u15_sm120a_guard_and_ptx_mma_helpers() -> None:
    src = NVFP4_MOE_CU.read_text(encoding="utf-8")

    # Verify MATE_NVFP4_HAS_SM120A_MMA macro guard.
    guard_m = re.search(
        r"#if\s+defined\(__CUDA_ARCH__\)\s*&&\s*\(__CUDA_ARCH__\s*>=\s*1200\).*?"
        r"#define\s+MATE_NVFP4_HAS_SM120A_MMA\s+1",
        src,
        re.DOTALL,
    )
    assert guard_m is not None, "Missing MATE_NVFP4_HAS_SM120A_MMA macro guard"
    guard_txt = guard_m.group(0)
    assert "CUDART_VERSION" in guard_txt and "12080" in guard_txt
    assert "__CUDA_ARCH_FEAT_SM120_ALL" in guard_txt
    assert "__CUDA_ARCH_FEAT_SM121_ALL" in guard_txt
    assert "__CUDA_ARCH_SPECIFIC__" in guard_txt
    assert "__CUDA_ARCH_FAMILY_SPECIFIC__" in guard_txt
    # Global MATE_ARCH_SM120A must stay host-only so multi-arch compute_120 PTX passes compile.
    assert "MATE_ARCH_SM120A" not in guard_txt
    assert "defined(MATE_ARCH_SM120A)" in src

    # Verify mma_m16n8k64_nvf4_sm120a PTX and guard.
    nvf4_body = _extract_function_body(src, r"void\s+mma_m16n8k64_nvf4_sm120a\s*\([^)]*\)")
    assert "#if MATE_NVFP4_HAS_SM120A_MMA" in nvf4_body
    assert (
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
    ) in nvf4_body

    # Verify mma_m16n8k32_mxfp8_sm120a PTX and guard.
    mxfp8_body = _extract_function_body(src, r"void\s+mma_m16n8k32_mxfp8_sm120a\s*\([^)]*\)")
    assert "#if MATE_NVFP4_HAS_SM120A_MMA" in mxfp8_body
    assert (
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0"
    ) in mxfp8_body

    # Verify sm_89+ FP8 fallback helper.
    fp8_body = _extract_function_body(src, r"void\s+mma_m16n8k32_fp8_e4m3\s*\([^)]*\)")
    assert "#if MATE_NVFP4_HAS_PTX_E4M3" in fp8_body
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in fp8_body

    # Verify on-the-fly activation quantizers.
    e2m1_body = _extract_function_body(src, r"uint32_t\s+f32x2_to_e2m1x2_sm120a\s*\([^)]*\)")
    assert "#if MATE_NVFP4_HAS_SM120A_MMA" in e2m1_body
    assert "cvt.rn.satfinite.e2m1x2.f32" in e2m1_body

    e4m3_body = _extract_function_body(src, r"uint32_t\s+f32x2_to_e4m3x2_sm120a\s*\([^)]*\)")
    assert "#if MATE_NVFP4_HAS_PTX_E4M3" in e4m3_body
    assert "cvt.rn.satfinite.e4m3x2.f32" in e4m3_body


def test_u15_sonicmoe_epilogue_and_dispatch_wiring() -> None:
    src = NVFP4_MOE_CU.read_text(encoding="utf-8")

    # Verify all 4 sm_120a grouped TC kernels exist.
    for kname in (
        "nvfp4_moe_gate_up_grouped_sm120a_tc_kernel",
        "nvfp4_moe_down_grouped_sm120a_tc_kernel",
        "mxfp8_moe_gate_up_grouped_sm120a_tc_kernel",
        "mxfp8_moe_down_grouped_sm120a_tc_kernel",
    ):
        assert kname in src, f"Missing kernel {kname}"

    # Verify SonicMoE N-interleaved SwiGLU epilogue halves accumulator regs (16 vs 32)
    # and uses __shfl_xor_sync(..., 4) + pack_f32x2_to_bf16x2.
    for gu_kernel in (
        "nvfp4_moe_gate_up_grouped_sm120a_tc_kernel",
        "mxfp8_moe_gate_up_grouped_sm120a_tc_kernel",
    ):
        body = _extract_function_body(src, rf"{gu_kernel}\s*\([^)]*\)")
        code_only = _strip_cpp_comments_and_strings(body)
        assert "float acc[TC_MAX_NT][4];" in code_only
        assert "acc_g" not in code_only and "acc_u" not in code_only
        assert "__shfl_xor_sync(0xFFFFFFFFu, acc[nt][0], 4)" in body
        assert "__shfl_xor_sync(0xFFFFFFFFu, acc[nt][2], 4)" in body
        assert "__shfl_xor_sync(0xFFFFFFFFu, v_lo0, 8)" in body
        assert "pack_f32x2_to_bf16x2(" in body
        assert "SM120A_GU_ROWS_PER_WARP" in body
        assert "SM120A_GU_ROWS_PER_CTA" in body

    # Verify host env override and K-alignment dispatch with BF16 TC fallback.
    assert "MATE_NVFP4_MOE_SM120A_MMA" in src
    assert "nvfp4_use_sm120a_mma(dev_idx)" in src
    assert "use_sm120a && ((hidden_size & 63) == 0)" in src
    assert "use_sm120a && ((inter_size & 63) == 0)" in src
    assert "use_sm120a && ((hidden_size & 31) == 0)" in src
    assert "use_sm120a && ((inter_size & 31) == 0)" in src
    assert "dispatch_nvfp4_gate_up_grouped_sm120a_tc(" in src
    assert "dispatch_mxfp8_gate_up_grouped_sm120a_tc(" in src


def test_u15_sm120a_gu_out_u32_stride_16b_aligned() -> None:
    """Regression: SM120A_GU_OUT_U32_STRIDE must keep uint4 SMEM loads 16B-aligned on odd rows."""
    src = NVFP4_MOE_CU.read_text(encoding="utf-8")
    m = re.search(r"constexpr\s+int\s+SM120A_GU_OUT_U32_STRIDE\s*=\s*(\d+)\s*;", src)
    assert m is not None, "Missing SM120A_GU_OUT_U32_STRIDE definition in mate_nvfp4_moe.cu"
    stride = int(m.group(1))
    assert stride >= 16, f"SM120A_GU_OUT_U32_STRIDE={stride} must cover at least 16 u32 (32 bf16)"
    assert (stride * 4) % 16 == 0, (
        f"SM120A_GU_OUT_U32_STRIDE={stride} ({stride * 4}B) is not 16-byte aligned for uint4 SMEM loads"
    )



# ---------------------------------------------------------------------------
# CPU bit-exact & numerical parity tests
# ---------------------------------------------------------------------------


def test_u15_sonicmoe_n_interleaved_warp_shuffle_epilogue_exact() -> None:
    """Bit-exact warp-level simulation of SonicMoE N-interleaved (gate, up) SwiGLU epilogue."""
    rng = np.random.default_rng(120)
    n_tokens = 8
    outer_s = np.float32(0.75)
    # 8 output channels per warp: gate[0..7], up[0..7]
    gate = rng.normal(0.0, 1.5, size=(8, n_tokens)).astype(np.float32)
    up = rng.normal(0.0, 1.5, size=(8, n_tokens)).astype(np.float32)

    # Interleave 16 MMA rows as row 2*j = gate[j], row 2*j+1 = up[j]
    mma_d = np.zeros((16, n_tokens), dtype=np.float32)
    for j in range(8):
        mma_d[2 * j] = gate[j]
        mma_d[2 * j + 1] = up[j]

    # Populate per-lane m16n8 fragment acc[lane][0..3]
    acc = np.zeros((32, 4), dtype=np.float32)
    for lane in range(32):
        gid = lane >> 2
        tig = lane & 3
        n0 = 2 * tig
        n1 = n0 + 1
        acc[lane, 0] = mma_d[gid, n0]
        acc[lane, 1] = mma_d[gid, n1]
        acc[lane, 2] = mma_d[gid + 8, n0]
        acc[lane, 3] = mma_d[gid + 8, n1]

    # Simulate __shfl_xor_sync(..., 4) for (gate, up) pairing + SwiGLU
    v_lo0 = np.zeros(32, dtype=np.float32)
    v_lo1 = np.zeros(32, dtype=np.float32)
    v_hi0 = np.zeros(32, dtype=np.float32)
    v_hi1 = np.zeros(32, dtype=np.float32)
    for lane in range(32):
        partner = lane ^ 4
        v_lo0[lane] = float(_silu(np.array([acc[lane, 0] * outer_s]))[0] * (acc[partner, 0] * outer_s))
        v_lo1[lane] = float(_silu(np.array([acc[lane, 1] * outer_s]))[0] * (acc[partner, 1] * outer_s))
        v_hi0[lane] = float(_silu(np.array([acc[lane, 2] * outer_s]))[0] * (acc[partner, 2] * outer_s))
        v_hi1[lane] = float(_silu(np.array([acc[lane, 3] * outer_s]))[0] * (acc[partner, 3] * outer_s))

    # Simulate __shfl_xor_sync(..., 8) + bf16x2 pack into sh_buf.out_u16[n][0..7]
    sh_out = np.zeros((n_tokens, 8), dtype=np.float32)
    for lane in range(32):
        gid = lane >> 2
        tig = lane & 3
        odd_lane = lane ^ 8
        if (gid & 3) == 0:
            pair_lo = gid >> 2  # 0 or 1 -> channels (0,1) or (2,3)
            pair_hi = pair_lo + 2  # 2 or 3 -> channels (4,5) or (6,7)
            n0 = 2 * tig
            n1 = n0 + 1
            sh_out[n0, 2 * pair_lo + 0] = _f32_to_bf16_roundtrip(np.array([v_lo0[lane]]))[0]
            sh_out[n0, 2 * pair_lo + 1] = _f32_to_bf16_roundtrip(np.array([v_lo0[odd_lane]]))[0]
            sh_out[n0, 2 * pair_hi + 0] = _f32_to_bf16_roundtrip(np.array([v_hi0[lane]]))[0]
            sh_out[n0, 2 * pair_hi + 1] = _f32_to_bf16_roundtrip(np.array([v_hi0[odd_lane]]))[0]

            sh_out[n1, 2 * pair_lo + 0] = _f32_to_bf16_roundtrip(np.array([v_lo1[lane]]))[0]
            sh_out[n1, 2 * pair_lo + 1] = _f32_to_bf16_roundtrip(np.array([v_lo1[odd_lane]]))[0]
            sh_out[n1, 2 * pair_hi + 0] = _f32_to_bf16_roundtrip(np.array([v_hi1[lane]]))[0]
            sh_out[n1, 2 * pair_hi + 1] = _f32_to_bf16_roundtrip(np.array([v_hi1[odd_lane]]))[0]

    expected = _f32_to_bf16_roundtrip((_silu(gate * outer_s) * (up * outer_s)).T)
    np.testing.assert_array_equal(sh_out, expected)


def _quantize_nvfp4_matrix(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [R, K] matrix into NVFP4 E2M1 nibbles (unpacked [R, K]) + UE4M3 block-16 scales."""
    rows, cols = w.shape
    assert cols % 16 == 0
    n_blk = cols // 16
    w_q = np.zeros((rows, cols), dtype=np.float32)
    scales = np.zeros((rows, n_blk), dtype=np.float32)
    for r in range(rows):
        for b in range(n_blk):
            blk = w[r, b * 16 : (b + 1) * 16]
            amax = float(np.max(np.abs(blk)))
            sb = _f32_to_ue4m3(max(amax / 6.0, 1.0 / 512.0))
            sf = _ue4m3_to_f32(sb)
            inv_s = 1.0 / max(sf, 1e-6)
            scales[r, b] = sf
            for k in range(16):
                nib = _f32_to_e2m1_nibble(float(blk[k]) * inv_s)
                w_q[r, b * 16 + k] = E2M1_TABLE[nib]
    return w_q, scales


def _nvfp4_sm120a_k64_matmul(
    x_bf16: np.ndarray,
    w_e2m1: np.ndarray,
    w_scales: np.ndarray,
    outer_scale: float,
) -> np.ndarray:
    """Reference model of mma_m16n8k64_nvf4_sm120a (scale_vec::4X.ue4m3) with on-the-fly E2M1 x quant."""
    m_cnt, k_dim = x_bf16.shape
    out_rows = w_e2m1.shape[0]
    assert k_dim % 64 == 0
    x_q, x_scales = _quantize_nvfp4_matrix(x_bf16)

    # Block-scaled m16n8k64 accumulation: sum over K16 micro-blocks (4 per K64).
    acc = np.zeros((m_cnt, out_rows), dtype=np.float32)
    for kb in range(k_dim // 16):
        xk = x_q[:, kb * 16 : (kb + 1) * 16] * x_scales[:, kb : kb + 1]
        wk = w_e2m1[:, kb * 16 : (kb + 1) * 16] * w_scales[:, kb : kb + 1]
        acc += xk @ wk.T
    return acc * np.float32(outer_scale)


@pytest.mark.parametrize(
    ("batch_m", "hidden_size", "inter_size"),
    [(9, 128, 64), (17, 128, 128), (32, 256, 128)],
)
def test_u15_nvfp4_m16n8k64_grouped_moe_cpu_parity(
    batch_m: int, hidden_size: int, inter_size: int
) -> None:
    rng = np.random.default_rng(1000 + batch_m + hidden_size + inter_size)
    x = _f32_to_bf16_roundtrip(rng.normal(0.0, 0.8, size=(batch_m, hidden_size)).astype(np.float32))
    w_gate_raw = rng.normal(0.0, 0.5, size=(inter_size, hidden_size)).astype(np.float32)
    w_up_raw = rng.normal(0.0, 0.5, size=(inter_size, hidden_size)).astype(np.float32)
    w_down_raw = rng.normal(0.0, 0.5, size=(hidden_size, inter_size)).astype(np.float32)

    wg_q, sg = _quantize_nvfp4_matrix(w_gate_raw)
    wu_q, su = _quantize_nvfp4_matrix(w_up_raw)
    wd_q, sd = _quantize_nvfp4_matrix(w_down_raw)
    outer13 = 0.85
    outer2 = 0.90

    # Dequantized FP32 reference using exact [E, 2*F, H/2] weights
    wg_f32 = (wg_q.reshape(inter_size, -1, 16) * sg[:, :, None]).reshape(inter_size, hidden_size)
    wu_f32 = (wu_q.reshape(inter_size, -1, 16) * su[:, :, None]).reshape(inter_size, hidden_size)
    wd_f32 = (wd_q.reshape(hidden_size, -1, 16) * sd[:, :, None]).reshape(hidden_size, inter_size)

    ref_mid = _f32_to_bf16_roundtrip(_silu((x @ wg_f32.T) * outer13) * ((x @ wu_f32.T) * outer13))
    ref_out = (ref_mid @ wd_f32.T) * outer2

    # Native sm_120a m16n8k64 path + SonicMoE SwiGLU epilogue
    g_sm120 = _nvfp4_sm120a_k64_matmul(x, wg_q, sg, outer13)
    u_sm120 = _nvfp4_sm120a_k64_matmul(x, wu_q, su, outer13)
    mid_sm120 = _f32_to_bf16_roundtrip(_silu(g_sm120) * u_sm120)
    out_sm120 = _nvfp4_sm120a_k64_matmul(mid_sm120, wd_q, sd, outer2)

    cos = float(
        np.dot(out_sm120.ravel(), ref_out.ravel())
        / (np.linalg.norm(out_sm120) * np.linalg.norm(ref_out) + 1e-12)
    )
    assert cos > 0.96, f"NVFP4 m16n8k64 cosine similarity too low: {cos:.5f}"

    # Bit-exact check when activations are exact E2M1 grid values with unit UE4M3 scale (amax == 6.0).
    x_exact = rng.choice(
        np.array([-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0], dtype=np.float32),
        size=(batch_m, hidden_size),
    )
    x_exact[:, 0::16] = 6.0
    g_exact = _nvfp4_sm120a_k64_matmul(x_exact, wg_q, sg, outer13)
    g_ref_exact = (x_exact @ wg_f32.T) * outer13
    np.testing.assert_allclose(g_exact, g_ref_exact, rtol=1e-5, atol=1e-4)


def _quantize_mxfp8_matrix(w: np.ndarray, scale_row_shift: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [R, K] matrix into FP8 E4M3FN + UE8M0 block-32 scales (1D or 2D [32,32])."""
    rows, cols = w.shape
    assert cols % 32 == 0
    n_blk = cols // 32
    row_group = 1 << scale_row_shift
    s_rows = (rows + row_group - 1) // row_group
    scales = np.zeros((s_rows, n_blk), dtype=np.float32)
    w_q = np.zeros((rows, cols), dtype=np.float32)
    for sr in range(s_rows):
        r0 = sr * row_group
        r1 = min(r0 + row_group, rows)
        for b in range(n_blk):
            blk = w[r0:r1, b * 32 : (b + 1) * 32]
            sb = _f32_to_ue8m0(float(np.max(np.abs(blk))))
            sf = _ue8m0_to_f32(sb)
            scales[sr, b] = sf
            inv_s = 1.0 / max(sf, 1e-30)
            for r in range(r0, r1):
                for k in range(32):
                    code = _f32_to_e4m3_byte(float(w[r, b * 32 + k]) * inv_s)
                    w_q[r, b * 32 + k] = _e4m3_byte_to_f32(code)
    return w_q, scales


def _mxfp8_sm120a_k32_matmul(
    x_bf16: np.ndarray,
    w_e4m3: np.ndarray,
    w_scales: np.ndarray,
    scale_row_shift: int = 0,
) -> np.ndarray:
    """Reference model of mma_m16n8k32_mxfp8_sm120a (scale_vec::1X.ue8m0)."""
    m_cnt, k_dim = x_bf16.shape
    out_rows = w_e4m3.shape[0]
    assert k_dim % 32 == 0
    x_q, x_scales = _quantize_mxfp8_matrix(x_bf16, scale_row_shift=0)
    row_indices = np.arange(out_rows) >> scale_row_shift
    w_row_scales = w_scales[row_indices]

    acc = np.zeros((m_cnt, out_rows), dtype=np.float32)
    for kb in range(k_dim // 32):
        xk = x_q[:, kb * 32 : (kb + 1) * 32] * x_scales[:, kb : kb + 1]
        wk = w_e4m3[:, kb * 32 : (kb + 1) * 32] * w_row_scales[:, kb : kb + 1]
        acc += xk @ wk.T
    return acc


@pytest.mark.parametrize(
    ("batch_m", "hidden_size", "inter_size", "scale_row_shift"),
    [
        (9, 128, 64, 0),
        (17, 128, 128, 5),
        (32, 256, 128, 0),
    ],
)
def test_u15_mxfp8_m16n8k32_grouped_moe_cpu_parity(
    batch_m: int, hidden_size: int, inter_size: int, scale_row_shift: int
) -> None:
    rng = np.random.default_rng(2000 + batch_m + hidden_size + inter_size + scale_row_shift)
    x = _f32_to_bf16_roundtrip(rng.normal(0.0, 0.9, size=(batch_m, hidden_size)).astype(np.float32))
    w_gate_raw = rng.normal(0.0, 0.5, size=(inter_size, hidden_size)).astype(np.float32)
    w_up_raw = rng.normal(0.0, 0.5, size=(inter_size, hidden_size)).astype(np.float32)
    w_down_raw = rng.normal(0.0, 0.5, size=(hidden_size, inter_size)).astype(np.float32)

    wg_q, sg = _quantize_mxfp8_matrix(w_gate_raw, scale_row_shift=scale_row_shift)
    wu_q, su = _quantize_mxfp8_matrix(w_up_raw, scale_row_shift=scale_row_shift)
    wd_q, sd = _quantize_mxfp8_matrix(w_down_raw, scale_row_shift=scale_row_shift)

    # Exact dequantized FP32 reference
    sg_rows = sg[np.arange(inter_size) >> scale_row_shift]
    su_rows = su[np.arange(inter_size) >> scale_row_shift]
    sd_rows = sd[np.arange(hidden_size) >> scale_row_shift]
    wg_f32 = (wg_q.reshape(inter_size, -1, 32) * sg_rows[:, :, None]).reshape(inter_size, hidden_size)
    wu_f32 = (wu_q.reshape(inter_size, -1, 32) * su_rows[:, :, None]).reshape(inter_size, hidden_size)
    wd_f32 = (wd_q.reshape(hidden_size, -1, 32) * sd_rows[:, :, None]).reshape(hidden_size, inter_size)

    ref_g = x @ wg_f32.T
    ref_mid = _f32_to_bf16_roundtrip(_silu(ref_g) * (x @ wu_f32.T))
    ref_out = ref_mid @ wd_f32.T

    # Native sm_120a m16n8k32 MXFP8 path + SonicMoE SwiGLU epilogue
    g_sm120 = _mxfp8_sm120a_k32_matmul(x, wg_q, sg, scale_row_shift=scale_row_shift)
    u_sm120 = _mxfp8_sm120a_k32_matmul(x, wu_q, su, scale_row_shift=scale_row_shift)
    mid_sm120 = _f32_to_bf16_roundtrip(_silu(g_sm120) * u_sm120)
    out_sm120 = _mxfp8_sm120a_k32_matmul(mid_sm120, wd_q, sd, scale_row_shift=scale_row_shift)

    g_rel_err = float(np.linalg.norm(g_sm120 - ref_g) / (np.linalg.norm(ref_g) + 1e-12))
    assert g_rel_err < 0.03, f"MXFP8 single-layer relative error too high: {g_rel_err:.5f}"

    cos = float(
        np.dot(out_sm120.ravel(), ref_out.ravel())
        / (np.linalg.norm(out_sm120) * np.linalg.norm(ref_out) + 1e-12)
    )
    rel_err = float(np.linalg.norm(out_sm120 - ref_out) / (np.linalg.norm(ref_out) + 1e-12))
    assert cos > 0.998, f"MXFP8 m16n8k32 cosine similarity too low: {cos:.6f}"
    assert rel_err < 0.06, f"MXFP8 m16n8k32 2-layer relative error too high: {rel_err:.5f}"
