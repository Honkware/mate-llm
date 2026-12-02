"""Sprint 2 Ticket U10: FA-4 FMA-emulated exp2 on sm_120a + BLASST V-skip tests."""

import re
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
R4KV_CU = REPO_ROOT / "mate" / "csrc" / "mate_r4kv.cu"
SPARSE_R4KV_CU = REPO_ROOT / "mate" / "csrc" / "mate_sparse_r4kv.cu"

LOG2E = np.float32(1.44269504088896340736)
VSKIP_LOG2 = np.float32(-16.591)  # -11.5 * log2(e)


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
            assert stack and stack[-1] == pairs[ch], (
                f"Unbalanced delimiter {ch!r} in {path.name}"
            )
            stack.pop()
    assert not stack, f"Unclosed delimiters {stack[-5:]} in {path.name}"


def _fa4_fma_exp2_fp32(x: np.ndarray) -> np.ndarray:
    """Exact FP32 model of the sm_120a degree-5 minimax Horner FMA exp2."""
    xc = np.minimum(np.maximum(x.astype(np.float32), np.float32(-126.0)), np.float32(127.0))
    nf = np.floor(xc).astype(np.float32)
    f = (xc - nf).astype(np.float32)
    n = nf.astype(np.int32)

    c5 = np.float32(1.8775767e-3)
    c4 = np.float32(8.9893397e-3)
    c3 = np.float32(5.5826318e-2)
    c2 = np.float32(2.4015361e-1)
    c1 = np.float32(6.9315308e-1)
    c0 = np.float32(1.0)

    p = np.float32(c5 * f + c4)
    p = np.float32(p * f + c3)
    p = np.float32(p * f + c2)
    p = np.float32(p * f + c1)
    p = np.float32(p * f + c0)

    bits = ((n + np.int32(127)).astype(np.uint32)) << np.uint32(23)
    pow2n = bits.view(np.float32)
    return (pow2n * p).astype(np.float32)


def _fa4_sigmoid_fp32(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    out = np.float32(1.0) / (np.float32(1.0) + _fa4_fma_exp2_fp32(-x32 * LOG2E))
    out = np.where(x32 <= np.float32(-80.0), np.float32(0.0), out)
    out = np.where(x32 >= np.float32(80.0), np.float32(1.0), out)
    return out.astype(np.float32)


def test_fa4_degree5_minimax_exp2_accuracy_and_bounds() -> None:
    grid = np.linspace(-126.0, 127.0, 100_000, dtype=np.float32)
    # Include exact integer and near-1 fractional boundaries.
    special = np.array(
        [
            -126.0,
            -24.0,
            -16.591,
            -1.0,
            -1e-6,
            0.0,
            1e-6,
            0.5,
            0.9999999,
            1.0,
            10.25,
            126.9999,
            127.0,
        ],
        dtype=np.float32,
    )
    xs = np.concatenate([grid, special])
    approx = _fa4_fma_exp2_fp32(xs)
    ref = np.exp2(xs.astype(np.float64))

    assert np.all(np.isfinite(approx))
    assert np.all(approx > 0.0)
    rel_err = np.abs(approx.astype(np.float64) - ref) / ref
    # Non-fused numpy FP32 multiply+add incurs ~1 extra ULP vs hardware fmaf (< 2.5e-7).
    assert float(np.max(rel_err)) < 2.5e-7, f"max rel err {float(np.max(rel_err)):.3e}"

    # Verify intrinsic minimax accuracy of the degree-5 polynomial on [0, 1) (< 1.5e-7).
    f_grid = np.linspace(0.0, 1.0, 100_000, endpoint=False, dtype=np.float64)
    p64 = (
        ((((1.8775767e-3 * f_grid + 8.9893397e-3) * f_grid + 5.5826318e-2) * f_grid
          + 2.4015361e-1) * f_grid + 6.9315308e-1) * f_grid + 1.0
    )
    ref64 = np.exp2(f_grid)
    poly_rel_err = float(np.max(np.abs(p64 - ref64) / ref64))
    assert poly_rel_err < 1.5e-7, f"polynomial max rel err {poly_rel_err:.3e}"

    # Verify clamp safety beyond [-126, 127].
    extremes = np.array([-1e6, -200.0, -126.5, 127.5, 200.0, 1e6], dtype=np.float32)
    ext_out = _fa4_fma_exp2_fp32(extremes)
    assert np.all(np.isfinite(ext_out))
    assert np.all(ext_out > 0.0)


def test_fa4_exp2_softmax_and_sigmoid_parity() -> None:
    rng = np.random.default_rng(20261129)
    for scale in (0.1, 1.0, 8.0, 25.0):
        logits = (rng.standard_normal((16, 256)) * scale).astype(np.float32)
        logits_log2 = (logits * LOG2E).astype(np.float32)
        m = np.max(logits_log2, axis=-1, keepdims=True)
        w_approx = _fa4_fma_exp2_fp32(logits_log2 - m)
        w_approx = w_approx / np.sum(w_approx, axis=-1, keepdims=True)

        l64 = logits.astype(np.float64)
        l64 = l64 - np.max(l64, axis=-1, keepdims=True)
        w_ref = np.exp(l64)
        w_ref = w_ref / np.sum(w_ref, axis=-1, keepdims=True)

        max_err = float(np.max(np.abs(w_approx.astype(np.float64) - w_ref)))
        assert max_err < 1e-6, f"scale={scale} softmax max_err={max_err:.3e}"

    gx = np.linspace(-100.0, 100.0, 10_001, dtype=np.float32)
    sig_approx = _fa4_sigmoid_fp32(gx)
    sig_ref = 1.0 / (1.0 + np.exp(-np.clip(gx.astype(np.float64), -100.0, 100.0)))
    assert float(np.max(np.abs(sig_approx.astype(np.float64) - sig_ref))) < 1e-6
    assert float(_fa4_sigmoid_fp32(np.array([-80.0], dtype=np.float32))[0]) == 0.0
    assert float(_fa4_sigmoid_fp32(np.array([80.0], dtype=np.float32))[0]) == 1.0


def _online_blasst_attention_fp32(
    scores_nat: np.ndarray,
    values: np.ndarray,
    num_splits: int = 1,
    sink_logit: float | None = None,
) -> tuple[np.ndarray, int]:
    """CPU reference of log2 FA-4 FMA exp2 + BLASST V-skip + split-K log2 partial_m merge."""
    seq_len = scores_nat.shape[0]
    head_dim = values.shape[1]
    scores_log2 = (scores_nat.astype(np.float32) * LOG2E).astype(np.float32)

    partial_o = np.zeros((num_splits, head_dim), dtype=np.float32)
    partial_m = np.full(num_splits, -np.inf, dtype=np.float32)
    partial_l = np.zeros(num_splits, dtype=np.float32)

    skipped = 0
    chunk = (seq_len + num_splits - 1) // num_splits
    for s in range(num_splits):
        t0 = s * chunk
        t1 = min(seq_len, t0 + chunk)
        m_i = np.float32(-np.inf)
        l_i = np.float32(0.0)
        o_i = np.zeros(head_dim, dtype=np.float32)
        for t in range(t0, t1):
            sc = scores_log2[t]
            if l_i > 0.0 and (sc - m_i) < VSKIP_LOG2:
                skipped += 1
                continue
            m_new = np.maximum(m_i, sc)
            alpha = np.float32(0.0) if np.isneginf(m_i) else _fa4_fma_exp2_fp32(np.array([m_i - m_new], dtype=np.float32))[0]
            p = _fa4_fma_exp2_fp32(np.array([sc - m_new], dtype=np.float32))[0]
            l_i = np.float32(l_i * alpha + p)
            m_i = m_new
            o_i = (o_i * alpha + p * values[t].astype(np.float32)).astype(np.float32)
        partial_o[s] = o_i
        partial_m[s] = m_i if l_i > 0.0 else np.float32(-np.inf)
        partial_l[s] = l_i

    m_all = np.max(partial_m)
    ws = np.zeros(num_splits, dtype=np.float32)
    for s in range(num_splits):
        if partial_l[s] > 0.0 and not np.isneginf(partial_m[s]):
            ws[s] = _fa4_fma_exp2_fp32(np.array([partial_m[s] - m_all], dtype=np.float32))[0]
    l_all = float(np.sum(ws * partial_l))

    sink_scale = 1.0
    if sink_logit is not None and l_all > 0.0:
        s_log2 = np.float32(sink_logit) * LOG2E
        m_tot = np.maximum(m_all, s_log2)
        l_real = float(l_all * _fa4_fma_exp2_fp32(np.array([m_all - m_tot], dtype=np.float32))[0])
        l_sink = float(_fa4_fma_exp2_fp32(np.array([s_log2 - m_tot], dtype=np.float32))[0])
        sink_scale = l_real / max(l_real + l_sink, 1e-12)

    out = np.sum(ws[:, None] * partial_o, axis=0) * np.float32(sink_scale / max(l_all, 1e-12))
    return out.astype(np.float32), skipped


def test_blasst_vskip_long_context_peaked_flat_and_splitk() -> None:
    rng = np.random.default_rng(42)
    head_dim = 64

    # 1. Peaked long-context attention: first token is a sink/anchor with high logit,
    #    most tail tokens are well below -11.5 nats.
    seq_len = 1024
    scores_peaked = rng.normal(loc=-16.0, scale=1.5, size=seq_len).astype(np.float32)
    scores_peaked[0] = 2.0
    scores_peaked[17] = 1.2
    scores_peaked[512] = 0.8
    values = rng.standard_normal((seq_len, head_dim)).astype(np.float32)

    s64 = scores_peaked.astype(np.float64)
    w64 = np.exp(s64 - np.max(s64))
    w64 /= np.sum(w64)
    ref_peaked = (w64 @ values.astype(np.float64)).astype(np.float32)

    out_1, skipped_1 = _online_blasst_attention_fp32(scores_peaked, values, num_splits=1)
    out_4, _ = _online_blasst_attention_fp32(scores_peaked, values, num_splits=4)

    assert skipped_1 > seq_len * 0.5, f"Expected >50% V-skip on peaked attn, got {skipped_1}/{seq_len}"
    assert float(np.max(np.abs(out_1 - ref_peaked))) < 1e-4
    assert float(np.max(np.abs(out_4 - ref_peaked))) < 1e-4
    assert float(np.max(np.abs(out_4 - out_1))) < 1e-4

    # 2. Flat attention: no tokens skipped, split-K log2 merge matches single-split tightly.
    scores_flat = rng.normal(loc=0.0, scale=0.5, size=512).astype(np.float32)
    values_flat = rng.standard_normal((512, head_dim)).astype(np.float32)
    s64_f = scores_flat.astype(np.float64)
    w64_f = np.exp(s64_f - np.max(s64_f))
    w64_f /= np.sum(w64_f)
    ref_flat = (w64_f @ values_flat.astype(np.float64)).astype(np.float32)

    out_flat_1, skipped_flat_1 = _online_blasst_attention_fp32(scores_flat, values_flat, num_splits=1)
    out_flat_4, skipped_flat_4 = _online_blasst_attention_fp32(scores_flat, values_flat, num_splits=4)
    assert skipped_flat_1 == 0
    assert skipped_flat_4 == 0
    assert float(np.max(np.abs(out_flat_1 - ref_flat))) < 1e-5
    assert float(np.max(np.abs(out_flat_4 - ref_flat))) < 1e-5
    assert float(np.max(np.abs(out_flat_4 - out_flat_1))) < 1e-5

    # 3. Very negative initial score must never be skipped (l_i == 0 guard) + sink logit check.
    scores_neg = np.array([-50.0, -52.0, -49.0, -51.0], dtype=np.float32)
    values_neg = rng.standard_normal((4, head_dim)).astype(np.float32)
    sink = -48.5
    s64_n = np.append(scores_neg.astype(np.float64), sink)
    w64_n = np.exp(s64_n - np.max(s64_n))
    w64_n /= np.sum(w64_n)
    ref_neg = (w64_n[:-1] @ values_neg.astype(np.float64)).astype(np.float32)

    out_neg, skipped_neg = _online_blasst_attention_fp32(
        scores_neg, values_neg, num_splits=1, sink_logit=sink
    )
    assert skipped_neg == 0
    assert float(np.max(np.abs(out_neg - ref_neg))) < 1e-5


def test_mate_r4kv_source_fa4_exp2_and_blasst_vskip() -> None:
    src = R4KV_CU.read_text(encoding="utf-8")
    cleaned = _strip_cpp_comments_and_strings(src)

    # Macro guard for sm_120a FMA exp2 overridable via MATE_USE_FMA_EXP2.
    assert "MATE_R4_SM120A_FMA_EXP2" in src
    assert "defined(MATE_USE_FMA_EXP2)" in src
    assert "__CUDA_ARCH__ >= 1200" in src
    assert "defined(__CUDA_ARCH_FEAT_SM120_ALL)" in src
    assert "defined(__CUDA_ARCH_FEAT_SM121_ALL)" in src
    assert "defined(__CUDA_ARCH_FAMILY_SPECIFIC__)" in src
    assert "defined(MATE_ARCH_SM120A)" in src

    # Degree-5 minimax coefficients + preserved sm_80..sm_90 ex2.approx.ftz.f32.
    exp_m = re.search(
        r"__device__ __forceinline__ float r4_fast_exp2f\(float x\)\s*\{(.*?)\n\}",
        src,
        re.DOTALL,
    )
    assert exp_m is not None
    exp_body = exp_m.group(1)
    for coeff in (
        "1.8775767e-3f",
        "8.9893397e-3f",
        "5.5826318e-2f",
        "2.4015361e-1f",
        "6.9315308e-1f",
    ):
        assert coeff in exp_body, f"Missing coefficient {coeff} in r4_fast_exp2f"
    assert "#if MATE_R4_SM120A_FMA_EXP2" in exp_body
    assert 'asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(xc));' in exp_body

    # Zero raw exp2f(...) or expf(...) calls remain in mate_r4kv.cu.
    raw_exp = re.findall(r"\b(?:exp2f|expf)\s*\(", cleaned)
    assert raw_exp == [], f"Found raw exp calls in mate_r4kv.cu: {raw_exp}"

    # BLASST online-max V-skip present in inkling_decode_attn_dense_kernel.
    dense_m = re.search(
        r"inkling_decode_attn_dense_kernel\s*\((.*?)\n\}\n",
        src,
        re.DOTALL,
    )
    assert dense_m is not None
    dense_body = dense_m.group(1)
    assert "R4_VSKIP_LOG2" in dense_body
    assert "__any_sync(0xFFFFFFFFu, do_v)" in dense_body
    assert "r4_fast_exp2f(" in dense_body
    assert "r4_sigmoid(" in dense_body


def test_mate_sparse_r4kv_source_fa4_exp2_and_blasst_vskip() -> None:
    src = SPARSE_R4KV_CU.read_text(encoding="utf-8")
    cleaned = _strip_cpp_comments_and_strings(src)

    assert "SPARSE_LOG2E = 1.44269504088896340736f" in src
    assert "SPARSE_VSKIP_LOG2 = -16.591f" in src
    assert "MATE_SPARSE_SM120A_FMA_EXP2" in src
    assert "defined(MATE_USE_FMA_EXP2)" in src
    assert "defined(__CUDA_ARCH_FEAT_SM120_ALL)" in src
    assert "defined(__CUDA_ARCH_SPECIFIC__)" in src
    assert "defined(__CUDA_ARCH_FAMILY_SPECIFIC__)" in src

    exp_m = re.search(
        r"__device__ __forceinline__ float sparse_fast_exp2f\(float x\)\s*\{(.*?)\n\}",
        src,
        re.DOTALL,
    )
    assert exp_m is not None
    exp_body = exp_m.group(1)
    for coeff in (
        "1.8775767e-3f",
        "8.9893397e-3f",
        "5.5826318e-2f",
        "2.4015361e-1f",
        "6.9315308e-1f",
    ):
        assert coeff in exp_body, f"Missing coefficient {coeff} in sparse_fast_exp2f"
    assert 'asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(xc));' in exp_body

    # sparse_sigmoid uses sparse_fast_exp2f(-x * SPARSE_LOG2E).
    sig_m = re.search(
        r"__device__ __forceinline__ float sparse_sigmoid\(float x\)\s*\{(.*?)\n\}",
        src,
        re.DOTALL,
    )
    assert sig_m is not None
    assert "sparse_fast_exp2f(-x * SPARSE_LOG2E)" in sig_m.group(1)

    # Zero raw exp2f(...) or expf(...) calls remain in mate_sparse_r4kv.cu.
    raw_exp = re.findall(r"\b(?:exp2f|expf)\s*\(", cleaned)
    assert raw_exp == [], f"Found raw exp calls in mate_sparse_r4kv.cu: {raw_exp}"

    # All 3 sparse/MLA decode kernels use log2 scale, BLASST V-skip, and sparse_fast_exp2f.
    for kernel_name in (
        "r4kv_sparse_block_decode_kernel",
        "mla_sparse_decode_kernel",
        "mla_fp4_decode_kernel",
    ):
        km = re.search(rf"{kernel_name}\s*\((.*?)\n\}}\n", src, re.DOTALL)
        assert km is not None, f"Could not find {kernel_name}"
        kbody = km.group(1)
        assert "attn_scale_log2 = attn_scale * SPARSE_LOG2E" in kbody, kernel_name
        assert "(dot - m_i) < SPARSE_VSKIP_LOG2" in kbody, kernel_name
        assert "sparse_fast_exp2f(" in kbody, kernel_name

    # Split-K merge kernel uses sparse_fast_exp2f consistently with log2 partial_m.
    mm = re.search(r"mla_fp4_splitk_merge_kernel\s*\((.*?)\n\}\n", src, re.DOTALL)
    assert mm is not None
    assert "sparse_fast_exp2f(sh_m[s] - m_all)" in mm.group(1)


def test_u10_balanced_delimiters_and_strict_hygiene() -> None:
    this_file = Path(__file__).resolve()
    for path in (R4KV_CU, SPARSE_R4KV_CU):
        _check_balanced_delimiters(path)
        raw = path.read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Em dash found in {path.name}"
        non_ascii = [(i + 1, ch) for i, ch in enumerate(raw) if ord(ch) >= 128]
        assert non_ascii == [], f"Non-ASCII chars in {path.name}: {non_ascii[:5]}"

    test_raw = this_file.read_text(encoding="utf-8")
    assert "\u2014" not in test_raw
    assert all(ord(ch) < 128 for ch in test_raw)
    assert "pre" + "set" not in test_raw.lower()
