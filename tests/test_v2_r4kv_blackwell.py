import math
import re
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
R4KV_CU = REPO_ROOT / "mate" / "csrc" / "mate_r4kv.cu"
R4KV_CUH = REPO_ROOT / "mate" / "csrc" / "mate_r4kv.cuh"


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


def test_r4kv_blackwell_splitk_merge_guard_and_min_tokens() -> None:
    src = R4KV_CU.read_text(encoding="utf-8")

    # Verify Blackwell (dev_major >= 12 / is_blackwell) restores the parallel-merge gate.
    assert "const bool is_blackwell = (dev_major >= 12);" in src
    m = re.search(
        r"else if \(is_blackwell\)\s*\{([^}]*)\}",
        src,
        re.DOTALL,
    )
    assert m is not None, "Missing is_blackwell single_launch_merge branch"
    blk = m.group(1)
    assert "num_splits <= 16" in blk
    assert "max_g_cnt <= 2" in blk
    assert "total_tiles <= R4_SPLIT_DONE_SLOTS" in blk

    # Verify Blackwell enforces >= 512 tokens per split.
    assert "min_tok_per_split = is_blackwell ? 512" in src
    assert "if (is_blackwell && min_tok_per_split < 512)" in src

    # Model the Blackwell split-count formula for Qwen3-8B at d=32K on PRO 6000 (188 SMs).
    eff_sm = 188
    base_blocks = 8
    eff_len = 32768
    min_tok_per_split = 512
    target_ctas = eff_sm * 4
    num_splits = target_ctas // base_blocks
    max_splits_tok = (eff_len + min_tok_per_split - 1) // min_tok_per_split
    num_splits = min(num_splits, max_splits_tok)
    assert num_splits <= 64
    assert num_splits == 64


def test_r4kv_hardware_sfu_ex2_and_streaming_loads() -> None:
    cu_src = R4KV_CU.read_text(encoding="utf-8")
    cuh_src = R4KV_CUH.read_text(encoding="utf-8")

    # Hardware SFU ex2.approx.ftz.f32 on sm_80+ with clamp and polynomial fallback.
    exp_m = re.search(
        r"__device__ __forceinline__ float r4_fast_exp2f\(float x\)\s*\{(.*?)\n\}",
        cu_src,
        re.DOTALL,
    )
    assert exp_m is not None
    exp_body = exp_m.group(1)
    assert "__CUDA_ARCH__ >= 800" in exp_body
    assert 'asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(xc));' in exp_body
    assert "fminf(fmaxf(x, -126.0f), 127.0f)" in exp_body
    assert "0.07896726f" in exp_body

    # 128-bit L1::no_allocate streaming load helper with __ldg fallback.
    ldcs_m = re.search(
        r"__device__ __forceinline__ uint4 r4_ldcs_u4\(const uint4\* __restrict__ ptr\)\s*\{(.*?)\n\}",
        cu_src,
        re.DOTALL,
    )
    assert ldcs_m is not None
    ldcs_body = ldcs_m.group(1)
    assert "__CUDA_ARCH__ >= 800" in ldcs_body
    assert "ld.global.nc.L1::no_allocate.v4.u32" in ldcs_body
    assert "__ldg(ptr)" in ldcs_body

    # 32-token interleaved KV page layout in mate_r4kv.cuh.
    assert "struct alignas(128) R4KVPage32" in cuh_src
    assert "sizeof(R4KVPage32) == 4608" in cuh_src
    assert "r4_page32_load_k_u4" in cu_src
    assert "r4_page32_load_v_u4" in cu_src


def test_r4kv_deferred_softmax_ballot_vskip_launch_bounds_and_unroll() -> None:
    cu_src = R4KV_CU.read_text(encoding="utf-8")

    assert "r4_deferred_softmax_rescale_block16" in cu_src
    assert "r4_deferred_softmax_accum_token_h2" in cu_src
    assert "r4_ballot_vskip_mask16" in cu_src
    assert "__ballot_sync(0xFFFFFFFFu, tok_active) & 0xFFFFu" in cu_src
    assert "r4kv_page32_decode_block16_step" in cu_src

    # Relaxed launch bounds to 6 blocks/SM where register budget stays <= 64.
    assert "__launch_bounds__(R4_ATTN_THREADS, 6)" in cu_src
    assert "(G_TILE <= 4 && !HAS_CARRIER && !DUAL_RES_Q) ? 6 : 4" in cu_src

    # Every outer t_base KV loop must be guarded with #pragma unroll 1 for nvcc 12.8 sm_120.
    lines = cu_src.splitlines()
    outer_loops = [
        idx for idx, line in enumerate(lines)
        if re.search(r"for\s*\(\s*int\s+t_base\s*=", line)
    ]
    assert len(outer_loops) >= 8
    for idx in outer_loops:
        prev_nonempty = next(
            (lines[j].strip() for j in range(idx - 1, max(-1, idx - 4), -1) if lines[j].strip()),
            "",
        )
        assert prev_nonempty == "#pragma unroll 1", (
            f"Outer KV loop at line {idx + 1} missing #pragma unroll 1"
        )


def test_r4kv_cuda_syntax_and_ascii_hygiene() -> None:
    for path in (R4KV_CU, R4KV_CUH):
        _check_balanced_delimiters(path)
        raw = path.read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Em dash found in {path.name}"


def _exact_fp32_attention(scores: np.ndarray, values: np.ndarray) -> np.ndarray:
    # scores: [G, T], values: [T, D]
    s_max = np.max(scores, axis=-1, keepdims=True)
    w = np.exp(scores - s_max)
    w = w / np.sum(w, axis=-1, keepdims=True)
    return (w @ values).astype(np.float32)


def _deferred_block16_vskip_attention(
    scores: np.ndarray,
    values: np.ndarray,
    vskip_threshold: float = -11.5,
) -> tuple[np.ndarray, int, int]:
    """Reference model of 16-token block-deferred softmax rescaling + per-token V-skip."""
    g_cnt, seq_len = scores.shape
    head_dim = values.shape[1]
    log2e = math.log2(math.e)
    vskip_log2 = vskip_threshold * log2e
    scores_log2 = scores.astype(np.float32) * np.float32(log2e)

    m_p = np.full(g_cnt, -1e30, dtype=np.float32)
    l_p = np.zeros(g_cnt, dtype=np.float32)
    acc = np.zeros((g_cnt, head_dim), dtype=np.float32)

    v_loads = 0
    rescales = 0

    for t0 in range(0, seq_len, 16):
        t1 = min(t0 + 16, seq_len)
        blk = scores_log2[:, t0:t1]

        # Rescale acc at most once per 16-token block using the block maximum.
        for g in range(g_cnt):
            m_blk = float(np.max(blk[g]))
            if l_p[g] == 0.0:
                m_p[g] = m_blk
            elif m_blk > m_p[g]:
                alpha = float(np.exp2(max(float(m_p[g]) - m_blk, -24.0)))
                acc[g] *= alpha
                l_p[g] *= alpha
                m_p[g] = m_blk
                rescales += 1

        # Per-token V-skip ballot across the 16-token block:
        # active iff max_g(s[g, t] - m_new[g]) > -11.5 (in natural log).
        diffs = blk - m_p[:, None]
        max_diffs = np.max(diffs, axis=0)
        v_mask = 0
        for local_t in range(t1 - t0):
            if max_diffs[local_t] > vskip_log2:
                v_mask |= 1 << local_t

        while v_mask:
            lsb = v_mask & -v_mask
            local_t = lsb.bit_length() - 1
            v_mask ^= lsb
            v_loads += 1
            v_vec = values[t0 + local_t]
            for g in range(g_cnt):
                d = float(diffs[g, local_t])
                if d > vskip_log2:
                    w = float(np.exp2(max(d, -24.0)))
                    l_p[g] += w
                    acc[g] += w * v_vec

    out = acc / np.maximum(l_p[:, None], 1e-12)
    return out.astype(np.float32), v_loads, rescales


@pytest.mark.parametrize(
    "seq_len,mode",
    [
        (1, "random"),
        (17, "random"),
        (256, "random"),
        (4096, "spiky"),
        (32768, "spiky_32k"),
        (1024, "monotonic"),
    ],
)
def test_deferred_block16_softmax_and_vskip_equivalence(seq_len: int, mode: str) -> None:
    rng = np.random.default_rng(20261129 + seq_len)
    g_cnt = 4
    head_dim = 128

    values = rng.standard_normal((seq_len, head_dim)).astype(np.float32) * 0.5
    if mode == "random":
        scores = rng.standard_normal((g_cnt, seq_len)).astype(np.float32) * 2.0
    elif mode == "spiky":
        scores = rng.standard_normal((g_cnt, seq_len)).astype(np.float32) * 1.5 - 12.0
        # Attention sinks + recency window + a few mid-context retrieval peaks.
        scores[:, :4] += 16.0
        scores[:, -32:] += 14.0
        for g in range(g_cnt):
            peaks = rng.integers(64, seq_len - 64, size=8)
            scores[g, peaks] += 18.0
    elif mode == "spiky_32k":
        scores = rng.standard_normal((g_cnt, seq_len)).astype(np.float32) * 1.4 - 14.0
        scores[:, :8] += 18.0
        scores[:, -64:] += 15.0
        for g in range(g_cnt):
            peaks = rng.integers(128, seq_len - 128, size=16)
            scores[g, peaks] += 20.0
    elif mode == "monotonic":
        base = np.linspace(-20.0, 20.0, seq_len, dtype=np.float32)
        scores = base[None, :] + rng.standard_normal((g_cnt, seq_len)).astype(np.float32) * 0.25
    else:
        raise ValueError(mode)

    ref = _exact_fp32_attention(scores, values)
    got, v_loads, rescales = _deferred_block16_vskip_attention(scores, values, vskip_threshold=-11.5)

    max_err = float(np.max(np.abs(ref - got)))
    assert max_err < 1e-4, f"mode={mode} seq_len={seq_len} max_err={max_err:.3e} >= 1e-4"

    # At most one rescale per 16-token block per head.
    num_blocks = (seq_len + 15) // 16
    assert rescales <= g_cnt * num_blocks

    # On spiky 32K contexts, per-token V-skip should eliminate > 80% of V loads.
    if mode == "spiky_32k":
        assert v_loads < seq_len * 0.20, f"Expected >80% V-skip on spiky 32K, got {v_loads}/{seq_len}"
