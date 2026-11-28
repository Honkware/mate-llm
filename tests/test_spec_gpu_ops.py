"""Tests for Engine 1: GPU speculative verification, Top-P/Min-P sampler, and CppSuffixTrie."""
from __future__ import annotations

import math
from pathlib import Path
import random

import pytest
import torch

from mate.cuda_ext._build import _strip_cpp_comments_and_strings
from mate.cuda_ext._ops_spec import (
    CppSuffixTrie,
    gpu_sample_top_p_min_p,
    spec_verify_greedy,
    spec_verify_stochastic,
)

_CSRC_DIR = Path(__file__).resolve().parent.parent / "mate" / "csrc"
_SPEC_CUH = _CSRC_DIR / "mate_spec_gpu.cuh"
_SPEC_CU = _CSRC_DIR / "mate_spec_gpu.cu"


def _chi2_sf_even_df(chi2_stat: float, df: int) -> float:
    """Exact upper-tail survival function P(Chi2(df) >= chi2_stat) for even df."""
    assert df > 0 and df % 2 == 0
    m = df // 2
    x = 0.5 * chi2_stat
    term = 1.0
    total = 1.0
    for k in range(1, m):
        term *= x / float(k)
        total += term
    return math.exp(-x) * total


def _assert_cuda_file_clean(path: Path, required_symbols: tuple[str, ...]) -> str:
    assert path.is_file(), f"missing CUDA source file: {path}"
    raw = path.read_bytes()
    non_ascii = [(idx, b) for idx, b in enumerate(raw) if b >= 128]
    assert not non_ascii, f"non-ASCII byte {non_ascii[0][1]} at offset {non_ascii[0][0]} in {path}"

    text = raw.decode("ascii")
    stripped = _strip_cpp_comments_and_strings(text)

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
            assert stack and stack[-1][0] == ch, f"unbalanced {ch!r} at line {line_no} in {path}"
            stack.pop()
    assert not stack, f"unclosed delimiter expecting {stack[-1][0]!r} from line {stack[-1][1]} in {path}"

    assert "roundf(" not in stripped, f"found roundf() in {path}; use rintf() instead"
    missing = [sym for sym in required_symbols if sym not in text]
    assert not missing, f"missing required symbols in {path}: {missing}"
    return stripped


def test_static_cuda_syntax_and_symbols() -> None:
    _assert_cuda_file_clean(
        _SPEC_CUH,
        (
            "mate_cuda_spec_verify_greedy",
            "mate_cuda_spec_verify_stochastic",
            "mate_cuda_gpu_sample_top_p_min_p",
            "MateCppSuffixTrie",
            "register_spec_gpu_ops",
        ),
    )
    stripped_cu = _assert_cuda_file_clean(
        _SPEC_CU,
        (
            "mate_cuda_spec_verify_greedy",
            "mate_cuda_spec_verify_stochastic",
            "mate_cuda_gpu_sample_top_p_min_p",
            "increment_step_counter_kernel",
            "gpu_sample_top_p_min_p_kernel",
            "spec_stochastic_verify_kernel",
            "MateCppSuffixTrie",
            "register_spec_gpu_ops",
            "getCurrentCUDAStream",
            "__shfl_down_sync",
            "__launch_bounds__",
            "pybind11/stl.h",
        ),
    )
    # Ensure step_counter[0] is never overwritten inside multi-block kernels (only epilogue += 1).
    assert "step_counter[0] =" not in stripped_cu
    assert "step_counter[0] += 1" in stripped_cu


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("id_dtype", [torch.int64, torch.int32])
def test_spec_verify_greedy_b1_all_cases(dtype: torch.dtype, id_dtype: torch.dtype) -> None:
    vocab = 32
    k = 4

    # Case 1: All K drafts accepted -> emit bonus token from position K.
    target = torch.full((1, k + 1, vocab), -5.0, dtype=dtype)
    expected = [3, 7, 11, 15, 29]
    for j, tok in enumerate(expected):
        target[0, j, tok] = 10.0
    draft = torch.tensor([[3, 7, 11, 15]], dtype=id_dtype)
    seq_lens = torch.tensor([12], dtype=torch.int32)

    out_tok, out_n, out_next = spec_verify_greedy(target, draft, seq_lens)
    assert int(out_n[0].item()) == 4
    assert int(out_next[0].item()) == 29
    assert out_tok[0, :5].tolist() == expected
    assert int(seq_lens[0].item()) == 12 + 5

    # Case 2: Partial acceptance (first 2 accepted, mismatch at j=2).
    draft_partial = torch.tensor([[3, 7, 9, 15]], dtype=id_dtype)
    seq_lens_2 = torch.tensor([20], dtype=torch.int32)
    out_tok_2, out_n_2, out_next_2 = spec_verify_greedy(target, draft_partial, seq_lens_2)
    assert int(out_n_2[0].item()) == 2
    assert int(out_next_2[0].item()) == 11
    assert out_tok_2[0, :3].tolist() == [3, 7, 11]
    assert int(seq_lens_2[0].item()) == 20 + 3

    # Case 3: Immediate mismatch at j=0 -> 0 accepted, correction token at j=0.
    draft_zero = torch.tensor([[0, 7, 11, 15]], dtype=id_dtype)
    seq_lens_3 = torch.tensor([5], dtype=torch.int32)
    out_tok_3, out_n_3, out_next_3 = spec_verify_greedy(target, draft_zero, seq_lens_3)
    assert int(out_n_3[0].item()) == 0
    assert int(out_next_3[0].item()) == 3
    assert out_tok_3[0, :1].tolist() == [3]
    assert int(seq_lens_3[0].item()) == 5 + 1


def test_spec_verify_greedy_batch_b8_and_inplace_buffers() -> None:
    bsz, k, vocab = 8, 5, 64
    target = torch.full((bsz, k + 1, vocab), -4.0, dtype=torch.float32)
    draft = torch.zeros((bsz, k), dtype=torch.int64)
    init_lens = torch.arange(10, 10 + bsz, dtype=torch.int32)
    seq_lens = init_lens.clone()

    # Configure batch slot b to accept exactly (b % (k + 1)) draft tokens.
    expected_n = []
    expected_next = []
    expected_prefixes = []
    for b in range(bsz):
        n_match = b % (k + 1)
        expected_n.append(n_match)
        row_targets = [(b * 7 + j * 3 + 1) % vocab for j in range(k + 1)]
        for j, tok in enumerate(row_targets):
            target[b, j, tok] = 9.0
        for j in range(k):
            if j < n_match:
                draft[b, j] = row_targets[j]
            else:
                draft[b, j] = (row_targets[j] + 1) % vocab
        expected_next.append(row_targets[n_match])
        expected_prefixes.append(row_targets[: n_match + 1])

    out_tokens = torch.empty((bsz, k + 1), dtype=torch.int64)
    out_n = torch.empty((bsz,), dtype=torch.int32)
    out_next = torch.empty((bsz,), dtype=torch.int64)

    ret_tok, ret_n, ret_next = spec_verify_greedy(
        target, draft, seq_lens, out_tokens, out_n, out_next
    )
    assert ret_tok is out_tokens
    assert ret_n is out_n
    assert ret_next is out_next
    assert out_n.tolist() == expected_n
    assert out_next.tolist() == expected_next
    assert seq_lens.tolist() == [int(init_lens[b].item()) + 1 + expected_n[b] for b in range(bsz)]
    for b in range(bsz):
        assert out_tokens[b, : expected_n[b] + 1].tolist() == expected_prefixes[b]


def test_spec_verify_stochastic_chi_square_lossless() -> None:
    # Exact Leviathan/Chen rejection sampling must yield first-position draws
    # statistically indistinguishable from target p = softmax(target_logits / T)
    # even when draft distribution q differs strongly from p.
    vocab = 7  # df = vocab - 1 = 6 (even -> exact closed-form chi-square p-value)
    n_trials = 6000
    k = 1
    temperature = 1.0

    p_logits_1d = torch.tensor([1.4, 0.9, 0.5, 0.2, -0.3, -0.7, -1.1], dtype=torch.float32)
    q_logits_1d = torch.tensor([-0.6, 1.3, -0.2, 0.8, 0.7, -0.5, 0.4], dtype=torch.float32)
    p_true = torch.softmax(p_logits_1d / temperature, dim=-1)
    q_true = torch.softmax(q_logits_1d / temperature, dim=-1)

    gen = torch.Generator()
    gen.manual_seed(20261128)
    draft_ids = torch.multinomial(q_true, num_samples=n_trials, replacement=True, generator=gen).unsqueeze(1)

    target_logits = torch.zeros((n_trials, k + 1, vocab), dtype=torch.float32)
    target_logits[:, 0, :] = p_logits_1d
    target_logits[:, 1, :] = p_logits_1d
    draft_logits = q_logits_1d.view(1, 1, vocab).expand(n_trials, k, vocab).contiguous()
    seq_lens = torch.zeros((n_trials,), dtype=torch.int32)
    step_counter = torch.zeros((1,), dtype=torch.int64)

    out_tokens, out_n, out_next = spec_verify_stochastic(
        target_logits,
        draft_logits,
        draft_ids,
        seq_lens,
        temperature=temperature,
        seed=42,
        step_counter=step_counter,
    )
    assert int(step_counter[0].item()) == 1
    assert torch.equal(seq_lens, out_n + 1)
    for b in range(0, n_trials, 250):
        n_acc = int(out_n[b].item())
        assert int(out_next[b].item()) == int(out_tokens[b, n_acc].item())

    observed = torch.bincount(out_tokens[:, 0], minlength=vocab).to(dtype=torch.float64)
    expected = p_true.to(dtype=torch.float64) * float(n_trials)
    chi2_stat = float(((observed - expected).pow(2) / expected).sum().item())
    p_val = _chi2_sf_even_df(chi2_stat, df=vocab - 1)
    assert p_val > 0.01, f"lossless stochastic verification failed chi-square: chi2={chi2_stat:.3f}, p={p_val:.5f}"


def test_spec_verify_stochastic_identical_distributions_and_step_counter() -> None:
    bsz, k, vocab = 8, 4, 16
    logits_base = torch.randn((bsz, k + 1, vocab), dtype=torch.float32)
    draft_logits = logits_base[:, :k, :].clone()
    draft_ids = torch.randint(0, vocab, (bsz, k), dtype=torch.int64)

    seq_a = torch.full((bsz,), 5, dtype=torch.int32)
    step_a = torch.tensor([7], dtype=torch.int64)
    tok_a, n_a, next_a = spec_verify_stochastic(
        logits_base, draft_logits, draft_ids, seq_a, temperature=1.0, seed=123, step_counter=step_a
    )
    # When p == q everywhere, acceptance probability is 1.0 for every draft token.
    assert n_a.tolist() == [k] * bsz
    assert seq_a.tolist() == [5 + k + 1] * bsz
    assert int(step_a[0].item()) == 8
    assert torch.equal(tok_a[:, :k], draft_ids)
    assert torch.equal(tok_a[:, k], next_a)

    # Identical (seed, step) must reproduce identical outputs.
    seq_b = torch.full((bsz,), 5, dtype=torch.int32)
    step_b = torch.tensor([7], dtype=torch.int64)
    tok_b, n_b, next_b = spec_verify_stochastic(
        logits_base, draft_logits, draft_ids, seq_b, temperature=1.0, seed=123, step_counter=step_b
    )
    assert torch.equal(tok_a, tok_b)
    assert torch.equal(n_a, n_b)
    assert torch.equal(next_a, next_b)


def test_gpu_sample_top_p_min_p_greedy_and_filtering() -> None:
    # 1. Greedy (temperature <= 0.0) across dtypes + lowest-index tie-breaking.
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        logits = torch.tensor(
            [
                [1.0, 4.0, 2.0, 4.0, -1.0],
                [-2.0, -3.0, -1.0, -5.0, -1.0],
            ],
            dtype=dtype,
        )
        step = torch.tensor([0], dtype=torch.int64)
        out = gpu_sample_top_p_min_p(logits, temperature=0.0, top_p=0.9, min_p=0.1, seed=7, step_counter=step)
        assert out.tolist() == [1, 2]
        assert int(step[0].item()) == 1

    # 2. Top-P nucleus truncation: probs = [0.55, 0.30, 0.10, 0.04, 0.01], top_p = 0.80 -> only {0, 1}.
    probs_top = torch.tensor([0.55, 0.30, 0.10, 0.04, 0.01], dtype=torch.float32)
    logits_top = torch.log(probs_top).unsqueeze(0).expand(4000, -1).contiguous()
    step_top = torch.zeros((1,), dtype=torch.int64)
    draws_top = gpu_sample_top_p_min_p(
        logits_top, temperature=1.0, top_p=0.80, min_p=0.0, seed=99, step_counter=step_top
    )
    assert int(step_top[0].item()) == 1
    unique_top = set(draws_top.tolist())
    assert unique_top == {0, 1}, f"unexpected tokens outside top_p nucleus: {unique_top}"
    c0 = int((draws_top == 0).sum().item())
    c1 = int((draws_top == 1).sum().item())
    emp_p0 = c0 / float(c0 + c1)
    exp_p0 = 0.55 / (0.55 + 0.30)
    assert abs(emp_p0 - exp_p0) < 0.03, f"top_p empirical p0={emp_p0:.4f} vs expected {exp_p0:.4f}"

    # 3. Top-P early exit when p_max >= top_p: only argmax allowed.
    probs_peak = torch.tensor([0.92, 0.05, 0.02, 0.01], dtype=torch.float32)
    logits_peak = torch.log(probs_peak).unsqueeze(0).expand(512, -1).contiguous()
    draws_peak = gpu_sample_top_p_min_p(logits_peak, temperature=1.0, top_p=0.85, min_p=0.0, seed=11)
    assert set(draws_peak.tolist()) == {0}

    # 4. Min-P filtering: p_max=0.60, min_p=0.25 -> thresh=0.15 -> only {0 (0.60), 1 (0.20)} survive.
    probs_min = torch.tensor([0.60, 0.20, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01], dtype=torch.float32)
    logits_min = torch.log(probs_min).unsqueeze(0).expand(4000, -1).contiguous()
    draws_min = gpu_sample_top_p_min_p(logits_min, temperature=1.0, top_p=1.0, min_p=0.25, seed=55)
    unique_min = set(draws_min.tolist())
    assert unique_min == {0, 1}, f"unexpected tokens below min_p threshold: {unique_min}"
    m0 = int((draws_min == 0).sum().item())
    m1 = int((draws_min == 1).sum().item())
    emp_m0 = m0 / float(m0 + m1)
    exp_m0 = 0.60 / (0.60 + 0.20)
    assert abs(emp_m0 - exp_m0) < 0.03, f"min_p empirical p0={emp_m0:.4f} vs expected {exp_m0:.4f}"

    # 5. Combined min_p + top_p filtering.
    # Raw probs: [0.50, 0.25, 0.15, 0.05, 0.05].
    # min_p=0.20 -> thresh=0.10 -> keeps {0, 1, 2} with renormalized probs [50/90, 25/90, 15/90].
    # top_p=0.75 -> 50/90 = 0.5556 < 0.75, 75/90 = 0.8333 >= 0.75 -> keeps only {0, 1}.
    probs_both = torch.tensor([0.50, 0.25, 0.15, 0.05, 0.05], dtype=torch.float32)
    logits_both = torch.log(probs_both).unsqueeze(0).expand(3000, -1).contiguous()
    draws_both = gpu_sample_top_p_min_p(logits_both, temperature=1.0, top_p=0.75, min_p=0.20, seed=77)
    assert set(draws_both.tolist()) == {0, 1}


def test_cpp_suffix_trie_observe_propose_and_crop_rollback() -> None:
    trie = CppSuffixTrie()
    assert trie.size() == 0
    assert trie.propose(4) == []

    # Base sequence with repeated 3-gram [10, 20, 30] -> continuation [40, 50, 10, 20].
    prefix = [10, 20, 30, 40, 50, 10, 20, 30]
    trie.observe(prefix)
    assert trie.size() == len(prefix)
    assert len(trie) == len(prefix)
    assert trie.propose(max_k=4, min_match_len=2, max_match_len=16) == [40, 50, 10, 20]
    assert trie.propose(max_k=2, min_match_len=2, max_match_len=16) == [40, 50]
    # Requiring min_match_len=4 has no match.
    assert trie.propose(max_k=4, min_match_len=4, max_match_len=16) == []

    # Append speculative tokens that introduce a newer occurrence of [10, 20, 30] -> [99, 88].
    extra = [99, 88, 10, 20, 30]
    trie.observe(extra)
    assert trie.size() == len(prefix) + len(extra)
    assert trie.propose(max_k=4, min_match_len=2, max_match_len=16) == [99, 88, 10, 20]

    # Exact rollback via crop() must restore the earlier match [40, 50, 10, 20].
    trie.crop(len(prefix))
    assert trie.size() == len(prefix)
    assert trie.propose(max_k=4, min_match_len=2, max_match_len=16) == [40, 50, 10, 20]

    # Cropping 1 more token leaves suffix [10, 20] -> continuation [30, 40, 50, 10].
    trie.crop(len(prefix) - 1)
    assert trie.size() == len(prefix) - 1
    assert trie.propose(max_k=4, min_match_len=2, max_match_len=16) == [30, 40, 50, 10]

    # Cropping beyond current size is a no-op; cropping to <= 0 clears everything.
    trie.crop(999)
    assert trie.size() == len(prefix) - 1
    trie.crop(0)
    assert trie.size() == 0
    assert trie.propose(4) == []

    # Test long match extension beyond kMaxIndexLen=16.
    long_block = list(range(100, 120))  # 20 unique tokens
    trie.observe(torch.tensor(long_block + [777, 888] + long_block, dtype=torch.int64))
    assert trie.propose(max_k=2, min_match_len=2, max_match_len=24) == [777, 888]

    trie.reset()
    assert trie.size() == 0
    assert trie.propose(4) == []


def test_cpp_suffix_trie_randomized_crop_exactness() -> None:
    rng = random.Random(1337)
    live = CppSuffixTrie()
    history: list[int] = []

    for _ in range(60):
        op = rng.random()
        if op < 0.65 or not history:
            # Observe 1..6 tokens drawn from a small alphabet to trigger frequent matches.
            chunk = [rng.randint(1, 5) for _ in range(rng.randint(1, 6))]
            live.observe(chunk)
            history.extend(chunk)
        else:
            new_len = rng.randint(0, len(history))
            live.crop(new_len)
            history = history[:new_len]

        ref = CppSuffixTrie()
        ref.observe(history)
        assert live.size() == len(history)
        for max_k in (1, 4, 8):
            assert live.propose(max_k, 2, 16) == ref.propose(max_k, 2, 16)
