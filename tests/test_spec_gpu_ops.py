"""Tests for Engine 1: GPU speculative verification, Top-P/Min-P sampler, and CppSuffixTrie."""
from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
import torch

from mate.cuda_ext._build import _strip_cpp_comments_and_strings
from mate.cuda_ext._ops_spec import (
    CppSuffixTrie,
    dflash2_candidate_selector,
    dflash2_selector_tree,
    gpu_sample_top_p_min_p,
    has_dflash2_tree_ops,
    spec_verify_greedy,
    spec_verify_stochastic,
    two_level_bf16_rescore,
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
            "mate_cuda_dflash2_selector_tree",
            "mate_cuda_two_level_bf16_rescore",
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
            "mate_cuda_dflash2_selector_tree",
            "mate_cuda_two_level_bf16_rescore",
            "dflash2_selector_tree_kernel",
            "two_level_bf16_rescore_stage1_kernel",
            "two_level_bf16_rescore_stage2_kernel",
            "int4_linear_splitk_reduce_kernel",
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
    assert "sh_x[" not in stripped_cu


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("id_dtype", [torch.int64, torch.int32])
def test_dflash2_selector_tree_topology_masks_and_greedy_root_parity(
    dtype: torch.dtype, id_dtype: torch.dtype
) -> None:
    assert isinstance(has_dflash2_tree_ops(), bool)

    k_steps, c_cnt, rank, v_cb, max_nodes = 7, 16, 64, 128, 16
    gen = torch.Generator()
    gen.manual_seed(20261202)

    h_proj = torch.randn((k_steps, rank), generator=gen, dtype=torch.float32).to(dtype=dtype)
    unary = torch.randn((k_steps, c_cnt), generator=gen, dtype=torch.float32).to(dtype=dtype)
    candidates = torch.randint(0, v_cb, (k_steps, c_cnt), generator=gen, dtype=id_dtype)
    pred_cb = (torch.randn((v_cb, rank), generator=gen, dtype=torch.float32) * 0.25).to(dtype=dtype)
    succ_cb = (torch.randn((v_cb, rank), generator=gen, dtype=torch.float32) * 0.25).to(dtype=dtype)
    anchor = torch.tensor([17], dtype=id_dtype)

    greedy_toks, _, _ = dflash2_candidate_selector(
        h_proj, unary, candidates, pred_cb, succ_cb, anchor, temperature=0.0
    )

    out_tokens, out_parent, out_pos, out_mask = dflash2_selector_tree(
        h_proj,
        unary,
        candidates,
        pred_cb,
        succ_cb,
        anchor,
        tree_temperature=1.25,
        max_nodes=max_nodes,
    )

    assert out_tokens.shape == (max_nodes,) and out_tokens.dtype == torch.int64
    assert out_parent.shape == (max_nodes,) and out_parent.dtype == torch.int32
    assert out_pos.shape == (max_nodes,) and out_pos.dtype == torch.int32
    assert out_mask.shape == (max_nodes,) and out_mask.dtype == torch.int32

    toks = out_tokens.tolist()
    parents = out_parent.tolist()
    pos_off = out_pos.tolist()
    masks = out_mask.tolist()

    assert toks[0] == 17
    assert parents[0] == -1
    assert pos_off[0] == 0
    assert masks[0] == 1
    assert toks[1] == int(greedy_toks[0].item())
    assert parents[1] == 0
    assert pos_off[1] == 1
    assert masks[1] == (1 | (1 << 1))

    for node in range(1, max_nodes):
        p = parents[node]
        assert 0 <= p < node
        assert pos_off[node] == pos_off[p] + 1
        assert 1 <= pos_off[node] <= k_steps
        assert masks[node] == (masks[p] | (1 << node))

    # [1, K, ...] 3D inputs and pre-allocated output buffers must match identically.
    buf_tok = torch.empty((max_nodes,), dtype=torch.int64)
    buf_par = torch.empty((max_nodes,), dtype=torch.int32)
    buf_pos = torch.empty((max_nodes,), dtype=torch.int32)
    buf_msk = torch.empty((max_nodes,), dtype=torch.int32)
    ret_tok, ret_par, ret_pos, ret_msk = dflash2_selector_tree(
        h_proj.unsqueeze(0),
        unary.unsqueeze(0),
        candidates.unsqueeze(0),
        pred_cb,
        succ_cb,
        anchor,
        1.25,
        max_nodes,
        buf_tok,
        buf_par,
        buf_pos,
        buf_msk,
    )
    assert ret_tok is buf_tok and ret_par is buf_par and ret_pos is buf_pos and ret_msk is buf_msk
    assert torch.equal(buf_tok, out_tokens)
    assert torch.equal(buf_par, out_parent)
    assert torch.equal(buf_pos, out_pos)
    assert torch.equal(buf_msk, out_mask)


def test_dflash2_selector_tree_multibranch_tiebreak_and_padding() -> None:
    k_steps, rank, v_cb = 4, 16, 32
    h_proj = torch.zeros((k_steps, rank), dtype=torch.float32)
    pred_cb = torch.zeros((v_cb, rank), dtype=torch.float32)
    succ_cb = torch.zeros((v_cb, rank), dtype=torch.float32)
    candidates = torch.tensor(
        [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
            [40, 41, 42, 43],
        ],
        dtype=torch.int64,
    )
    # Step 0 has two nearly tied top candidates (10 and 11), while step 1 splits sharply.
    # Step-0 logprobs for [2.0, 1.99, -20, -20] at T=1.0 are ~[-0.688, -0.698, ...].
    # Step-1 logprobs for [10.0, -20, -20, -20] have top child delta ~0.0, so node 1's best
    # child (~-0.688) beats step-0's second branch (~-0.698), and then step-0's second branch
    # (~-0.698) beats any lower-probability alternative if step 2 splits evenly!
    unary = torch.tensor(
        [
            [2.00, 1.99, -20.0, -20.0],
            [10.0, -20.0, -20.0, -20.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    anchor = torch.tensor([5], dtype=torch.int64)

    toks, parents, pos_off, masks = dflash2_selector_tree(
        h_proj, unary, candidates, pred_cb, succ_cb, anchor, tree_temperature=1.0, max_nodes=8
    )
    # Root 0 -> Node 1 (tok 10, pos 1, parent 0) -> Node 2 (tok 20, pos 2, parent 1).
    # At step 2 (uniform 4-way, logprob = -ln(4) = -1.386), children of node 2 have cum_logp
    # ~ -0.688 - 1.386 = -2.074, so Node 3 must branch back to step-0 runner-up tok 11 (parent 0)!
    assert toks[:5].tolist() == [5, 10, 20, 11, 20]
    assert parents[:5].tolist() == [-1, 0, 1, 0, 3]
    assert pos_off[:5].tolist() == [0, 1, 2, 1, 2]
    assert masks[2].item() == (1 | (1 << 1) | (1 << 2))
    assert masks[3].item() == (1 | (1 << 3))
    assert masks[4].item() == (1 | (1 << 3) | (1 << 4))

    # Exact tie-break check: equal unary scores must expand in increasing frontier index order.
    unary_tied = torch.zeros((2, 3), dtype=torch.float32)
    cands_tied = torch.tensor([[7, 8, 9], [14, 15, 16]], dtype=torch.int64)
    t_tie, p_tie, pos_tie, _ = dflash2_selector_tree(
        torch.zeros((2, rank)), unary_tied, cands_tied, pred_cb, succ_cb, anchor, 1.0, 6
    )
    # Step-0 children all have -ln(3); their step-1 children have -2*ln(3) < -ln(3), so
    # nodes 1, 2, 3 must pop step-0 cands [7, 8, 9] in exact index order 0, 1, 2, then
    # nodes 4, 5 pop node 1's children [14, 15] in order!
    assert t_tie.tolist() == [5, 7, 8, 9, 14, 15]
    assert p_tie.tolist() == [-1, 0, 0, 0, 1, 1]
    assert pos_tie.tolist() == [0, 1, 1, 1, 2, 2]

    # Frontier exhaustion padding check: K=1, C=2 yields only 2 real draft nodes; nodes 3..5 pad.
    t_pad, p_pad, pos_pad, m_pad = dflash2_selector_tree(
        torch.zeros((1, rank)),
        torch.tensor([[3.0, 1.0]], dtype=torch.float32),
        torch.tensor([[25, 26]], dtype=torch.int64),
        pred_cb,
        succ_cb,
        torch.tensor([99], dtype=torch.int64),  # also exercises anchor >= V_cb safe_pred clamp
        tree_temperature=1.0,
        max_nodes=6,
    )
    assert t_pad.tolist() == [99, 25, 26, 99, 99, 99]
    assert p_pad.tolist() == [-1, 0, 0, 0, 0, 0]
    assert pos_pad.tolist() == [0, 1, 1, 1, 1, 1]
    for node in range(3, 6):
        assert int(m_pad[node].item()) == (1 | (1 << node))


@pytest.mark.parametrize("h_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("k_dim", [64, 37])
def test_two_level_bf16_rescore_exact_extra_wins_padding_vocab_softcap_and_ties(
    h_dtype: torch.dtype, w_dtype: torch.dtype, k_dim: int
) -> None:
    m, vocab, c_cnt, e_cnt = 6, 96, 8, 4
    valid_vocab = 80
    softcap = 15.0

    gen = torch.Generator()
    gen.manual_seed(90210 + k_dim)
    hidden = torch.randn((m, k_dim), generator=gen, dtype=torch.float32).to(dtype=h_dtype)
    weight = torch.randn((vocab, k_dim), generator=gen, dtype=torch.float32).to(dtype=w_dtype)
    bias = (torch.randn((vocab,), generator=gen, dtype=torch.float32) * 0.5).to(dtype=w_dtype)

    # Full dense reference over [0, valid_vocab).
    dense = hidden.to(torch.float32) @ weight.to(torch.float32).t() + bias.to(torch.float32)
    dense = torch.tanh(dense / softcap) * softcap
    dense[:, valid_vocab:] = float("-inf")
    true_argmax = torch.argmax(dense, dim=-1)

    cand_ids = torch.zeros((m, c_cnt), dtype=torch.int64)
    extra_ids = torch.full((m, e_cnt), -1, dtype=torch.int32)

    # Row 0: true argmax present only in extra_ids (draft child beats INT4 top-C!).
    # Row 1: true argmax present in cand_ids; extra_ids has out-of-range (>= valid_vocab) and -1.
    # Row 2: duplicate ID across cand_ids and extra_ids.
    # Row 3..5: random valid subsets plus true_argmax placed in alternating tables.
    for row in range(m):
        win = int(true_argmax[row].item())
        suboptimal = [i for i in range(valid_vocab) if i != win][: c_cnt + 2]
        cand_ids[row] = torch.tensor(suboptimal[:c_cnt], dtype=torch.int64)
        if row == 0:
            extra_ids[row, 2] = win
        elif row == 1:
            cand_ids[row, 5] = win
            extra_ids[row, 0] = valid_vocab + 3  # huge score in raw weight? masked by valid_vocab!
            weight_row_boost = hidden[row].to(torch.float32) * 50.0
            weight.data[valid_vocab + 3] = weight_row_boost.to(dtype=w_dtype)
        elif row == 2:
            cand_ids[row, 3] = win
            extra_ids[row, 1] = win
        else:
            extra_ids[row, row % e_cnt] = win

    scratch_scores = torch.empty((m, 32), dtype=torch.float32)
    scratch_ids = torch.empty((m, 32), dtype=torch.int64)
    out_argmax = torch.empty((m,), dtype=torch.int64)

    ret = two_level_bf16_rescore(
        hidden,
        weight,
        bias,
        cand_ids,
        extra_ids,
        valid_vocab_size=valid_vocab,
        softcap=softcap,
        scratch_scores=scratch_scores,
        scratch_ids=scratch_ids,
        out_argmax=out_argmax,
    )
    assert ret is out_argmax
    assert torch.equal(out_argmax, true_argmax)

    # Tie-breaking and all-invalid fallback test:
    # Row 0 has identical weight/bias rows at IDs 41 and 12 (placed at cand slot 0 = 41, extra slot 0 = 12) -> must pick 12!
    # Row 1 has all negative / out-of-bounds IDs -> must output 0 cleanly.
    w_tie = torch.zeros((64, 16), dtype=w_dtype)
    v_ref = torch.ones((16,), dtype=w_dtype)
    w_tie[41] = v_ref
    w_tie[12] = v_ref
    h_tie = torch.ones((2, 16), dtype=h_dtype)
    c_tie = torch.tensor([[41, 5], [-1, 60]], dtype=torch.int64)
    e_tie = torch.tensor([[12, -1], [-5, 63]], dtype=torch.int64)
    res_tie = two_level_bf16_rescore(
        h_tie, w_tie, None, c_tie, e_tie, valid_vocab_size=50, softcap=0.0
    )
    assert res_tie.tolist() == [12, 0]


_GDN_CUH = _CSRC_DIR / "mate_gdn.cuh"
_GDN_CU = _CSRC_DIR / "mate_gdn.cu"


def test_batched_gdn_commit_and_r4kv_compact_cuda_symbols() -> None:
    _assert_cuda_file_clean(
        _SPEC_CUH,
        ("mate_cuda_r4kv_compact_batched",),
    )
    _assert_cuda_file_clean(
        _SPEC_CU,
        (
            "r4kv_compact_batched_kernel",
            "mate_cuda_r4kv_compact_batched",
        ),
    )
    _assert_cuda_file_clean(
        _GDN_CUH,
        ("mate_cuda_gdn_treewy_commit_batched",),
    )
    stripped_gdn = _assert_cuda_file_clean(
        _GDN_CU,
        (
            "gdn_treewy_commit_batched_128_kernel",
            "gdn_conv_commit_batched_kernel",
            "mate_cuda_gdn_treewy_commit_batched",
            "sh_G0[",
        ),
    )
    assert "sh_G0[i] * sq" in stripped_gdn
    assert "sh_G0[i] * sk" in stripped_gdn


@pytest.mark.parametrize("rate", ["r4v4", "r4v2"])
def test_static_r4kv_compact_range_wraparound_aliasing_and_fallback(rate: str) -> None:
    from mate.static_kv import StaticR4KVCache

    max_seq = 12
    cache = StaticR4KVCache(
        num_layers=3,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=max_seq,
        rate=rate,
        device="cpu",
        dtype=torch.bfloat16,
    )

    def _fill_pattern() -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        gen = torch.Generator()
        gen.manual_seed(1234 if rate == "r4v4" else 5678)
        for idx in range(cache.num_layers):
            cache.k_packed[idx].copy_(
                torch.randint(0, 256, cache.k_packed[idx].shape, generator=gen, dtype=torch.uint8)
            )
            cache.v_packed[idx].copy_(
                torch.randint(0, 256, cache.v_packed[idx].shape, generator=gen, dtype=torch.uint8)
            )
            cache.k_scales[idx].copy_(
                torch.randn(cache.k_scales[idx].shape, generator=gen, dtype=torch.float32).to(torch.float16)
            )
            cache.v_scales[idx].copy_(
                torch.randn(cache.v_scales[idx].shape, generator=gen, dtype=torch.float32).to(torch.float16)
            )
        return (
            [t.clone() for t in cache.k_packed],
            [t.clone() for t in cache.v_packed],
            [t.clone() for t in cache.k_scales],
            [t.clone() for t in cache.v_scales],
        )

    def _check_case(start_pos: int, path_indices: list[int]) -> None:
        ref_kp, ref_vp, ref_ks, ref_vs = _fill_pattern()
        cache.seq_len = max_seq
        cache.compact_range(start_pos, path_indices)
        assert cache.seq_len == min(start_pos + len(path_indices), max_seq)
        for idx in range(cache.num_layers):
            for dst_i, src_i in enumerate(path_indices):
                d_slot = (start_pos + dst_i) % max_seq
                s_slot = (start_pos + src_i) % max_seq
                assert torch.equal(cache.k_packed[idx][:, :, d_slot, :], ref_kp[idx][:, :, s_slot, :])
                assert torch.equal(cache.v_packed[idx][:, :, d_slot, :], ref_vp[idx][:, :, s_slot, :])
                assert torch.equal(cache.k_scales[idx][:, :, d_slot, :], ref_ks[idx][:, :, s_slot, :])
                assert torch.equal(cache.v_scales[idx][:, :, d_slot, :], ref_vs[idx][:, :, s_slot, :])

    # Single move, multi-move, overlapping cycle, wraparound across max_seq_len, and identity.
    _check_case(2, [0, 4])
    _check_case(1, [0, 5, 2, 7])
    _check_case(3, [2, 0, 1])
    _check_case(max_seq - 2, [0, 3, 1, 4])
    _check_case(4, [0, 1, 2])

    # Fallback for n_keep > 16.
    big_cache = StaticR4KVCache(
        num_layers=2,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=32,
        rate=rate,
        device="cpu",
        dtype=torch.bfloat16,
    )
    gen = torch.Generator()
    gen.manual_seed(999)
    for idx in range(2):
        big_cache.k_packed[idx].copy_(
            torch.randint(0, 256, big_cache.k_packed[idx].shape, generator=gen, dtype=torch.uint8)
        )
        big_cache.v_packed[idx].copy_(
            torch.randint(0, 256, big_cache.v_packed[idx].shape, generator=gen, dtype=torch.uint8)
        )
    ref_big_kp = [t.clone() for t in big_cache.k_packed]
    ref_big_vp = [t.clone() for t in big_cache.v_packed]
    big_path = [17 - i for i in range(18)]
    big_cache.seq_len = 32
    big_cache.compact_range(4, big_path)
    assert big_cache.seq_len == 22
    for idx in range(2):
        for dst_i, src_i in enumerate(big_path):
            assert torch.equal(
                big_cache.k_packed[idx][:, :, 4 + dst_i, :],
                ref_big_kp[idx][:, :, 4 + src_i, :],
            )
            assert torch.equal(
                big_cache.v_packed[idx][:, :, 4 + dst_i, :],
                ref_big_vp[idx][:, :, 4 + src_i, :],
            )


class _FakeCudaDevice:
    type = "cuda"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeCudaDevice)


class _FakeCudaTensor:
    """Minimal CPU-backed wrapper emulating CUDA tensor metadata for host-side wiring tests."""

    def __init__(self, data: torch.Tensor, device: _FakeCudaDevice | None = None) -> None:
        self._t = data
        self.device = device if device is not None else _FakeCudaDevice()

    @property
    def dtype(self) -> torch.dtype:
        return self._t.dtype

    @property
    def shape(self) -> torch.Size:
        return self._t.shape

    @property
    def ndim(self) -> int:
        return self._t.ndim

    def data_ptr(self) -> int:
        return int(self._t.data_ptr())

    def is_contiguous(self) -> bool:
        return bool(self._t.is_contiguous())

    def element_size(self) -> int:
        return int(self._t.element_size())

    def clone(self) -> _FakeCudaTensor:
        return _FakeCudaTensor(self._t.clone(), self.device)

    def copy_(self, src: _FakeCudaTensor | torch.Tensor, non_blocking: bool = False) -> _FakeCudaTensor:
        raw = src._t if isinstance(src, _FakeCudaTensor) else src
        self._t.copy_(raw)
        return self

    def to(self, *args: object, **kwargs: object) -> _FakeCudaTensor:
        dtype = kwargs.get("dtype", None)
        dev = kwargs.get("device", self.device)
        out_t = self._t.to(dtype=dtype) if dtype is not None else self._t.clone()
        return _FakeCudaTensor(out_t, dev if isinstance(dev, _FakeCudaDevice) else self.device)

    def view(self, *shape: int) -> _FakeCudaTensor:
        return _FakeCudaTensor(self._t.view(*shape), self.device)

    def transpose(self, dim0: int, dim1: int) -> _FakeCudaTensor:
        return _FakeCudaTensor(self._t.transpose(dim0, dim1), self.device)

    def index_select(self, dim: int, index: _FakeCudaTensor | torch.Tensor) -> _FakeCudaTensor:
        idx = index._t if isinstance(index, _FakeCudaTensor) else index
        return _FakeCudaTensor(self._t.index_select(dim, idx), self.device)

    def __getitem__(self, item: object) -> _FakeCudaTensor:
        return _FakeCudaTensor(self._t[item], self.device)

    def __setitem__(self, item: object, value: object) -> None:
        self._t[item] = value._t if isinstance(value, _FakeCudaTensor) else value

    def tolist(self) -> list:
        return self._t.tolist()


def test_static_r4kv_compact_range_batched_cuda_wiring_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import mate.static_kv as static_kv_mod

    fake_dev = _FakeCudaDevice()
    cache = static_kv_mod.StaticR4KVCache(
        num_layers=2,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=16,
        rate="r4v2",
        device="cpu",
        dtype=torch.bfloat16,
    )
    cache.device = fake_dev  # type: ignore[assignment]
    cache.k_packed = [_FakeCudaTensor(t, fake_dev) for t in cache.k_packed]  # type: ignore[assignment]
    cache.v_packed = [_FakeCudaTensor(t, fake_dev) for t in cache.v_packed]  # type: ignore[assignment]
    cache.k_scales = [_FakeCudaTensor(t, fake_dev) for t in cache.k_scales]  # type: ignore[assignment]
    cache.v_scales = [_FakeCudaTensor(t, fake_dev) for t in cache.v_scales]  # type: ignore[assignment]

    real_torch = static_kv_mod.torch

    class _TorchProxy:
        def __getattr__(self, name: str) -> object:
            return getattr(real_torch, name)

        def tensor(self, data: object, *args: object, **kwargs: object) -> object:
            dev = kwargs.pop("device", None)
            t = real_torch.tensor(data, *args, **kwargs)
            return _FakeCudaTensor(t, dev) if isinstance(dev, _FakeCudaDevice) else t

        def empty(self, *args: object, **kwargs: object) -> object:
            dev = kwargs.pop("device", None)
            kwargs.pop("pin_memory", None)
            t = real_torch.empty(*args, **kwargs)
            return _FakeCudaTensor(t, dev) if isinstance(dev, _FakeCudaDevice) else t

    calls: list[tuple] = []

    def _fake_compact_batched(*args: object) -> None:
        calls.append(args)

    fake_ext = types.SimpleNamespace(mate_cuda_r4kv_compact_batched=_fake_compact_batched)
    monkeypatch.setattr(static_kv_mod, "torch", _TorchProxy())
    monkeypatch.setattr(static_kv_mod.cuda_ext, "is_available", lambda: True)
    monkeypatch.setattr(static_kv_mod.cuda_ext, "get_cuda_ext", lambda: fake_ext)

    cache.seq_len = 14
    cache.compact_range(5, [0, 3, 2])
    assert len(calls) == 1
    assert cache.seq_len == 8
    (
        kp_ptrs,
        vp_ptrs,
        ks_ptrs,
        vs_ptrs,
        dev_path,
        s0,
        max_seq_len,
        n_kv_heads,
        kp_stride,
        ks_stride,
        kp_eb,
        ks_eb,
        vp_stride,
    ) = calls[0]
    assert kp_ptrs.tolist() == [t.data_ptr() for t in cache.k_packed]
    assert vp_ptrs.tolist() == [t.data_ptr() for t in cache.v_packed]
    assert ks_ptrs.tolist() == [t.data_ptr() for t in cache.k_scales]
    assert vs_ptrs.tolist() == [t.data_ptr() for t in cache.v_scales]
    assert dev_path.tolist() == [0, 3, 2]
    assert (s0, max_seq_len, n_kv_heads) == (5, 16, 2)
    assert (kp_stride, vp_stride, ks_stride, kp_eb, ks_eb) == (32, 16, 2, 1, 2)

    # Second call with unchanged buffers must reuse cached pointer tensors (zero rebuild).
    first_meta = cache._compact_cuda_meta
    cache.compact_range(6, [1, 4])
    assert len(calls) == 2
    assert cache._compact_cuda_meta is first_meta
    assert calls[1][4].tolist() == [1, 4]

    # Replacing a layer buffer must invalidate and rebuild pointer arrays.
    cache.k_packed[1] = _FakeCudaTensor(cache.k_packed[1]._t.clone(), fake_dev)  # type: ignore[index,attr-defined]
    cache.compact_range(2, [2, 0])
    assert len(calls) == 3
    assert cache._compact_cuda_meta is not first_meta
    assert calls[2][0].tolist() == [t.data_ptr() for t in cache.k_packed]


def test_ensure_gdn_commit_graph_batched_wiring_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import types
    import mate.hybrid_decode as hd_mod

    fake_dev = _FakeCudaDevice()
    real_torch = hd_mod.torch

    class _FakeStream:
        def __init__(self, device: object = None) -> None:
            self.device = device

        def wait_stream(self, other: object) -> None:
            pass

    class _FakeGraph:
        def __init__(self) -> None:
            self.replayed = 0

        def replay(self) -> None:
            self.replayed += 1

    class _FakeCudaNS:
        @staticmethod
        def is_available() -> bool:
            return False

        Stream = _FakeStream
        CUDAGraph = _FakeGraph

        @staticmethod
        def current_stream(device: object = None) -> _FakeStream:
            return _FakeStream(device)

        @staticmethod
        @contextlib.contextmanager
        def stream(s: object):
            yield

        @staticmethod
        @contextlib.contextmanager
        def graph(g: object):
            yield

    class _TorchProxy:
        cuda = _FakeCudaNS

        def __getattr__(self, name: str) -> object:
            return getattr(real_torch, name)

        def full(self, *args: object, **kwargs: object) -> _FakeCudaTensor:
            kwargs.pop("pin_memory", None)
            dev = kwargs.pop("device", None)
            t = real_torch.full(*args, **kwargs)
            return _FakeCudaTensor(t, dev if isinstance(dev, _FakeCudaDevice) else fake_dev)

        def tensor(self, data: object, *args: object, **kwargs: object) -> object:
            dev = kwargs.pop("device", None)
            t = real_torch.tensor(data, *args, **kwargs)
            return _FakeCudaTensor(t, dev) if isinstance(dev, _FakeCudaDevice) else t

        def cat(self, tensors: tuple, dim: int = 0) -> _FakeCudaTensor:
            raw = [t._t if isinstance(t, _FakeCudaTensor) else t for t in tensors]
            return _FakeCudaTensor(real_torch.cat(raw, dim=dim), fake_dev)

    def _make_stub_runner(ksz_per_layer: list[int], head_dims: list[int] | None = None) -> hd_mod.HybridFastDecodeRunner:
        runner = hd_mod.HybridFastDecodeRunner.__new__(hd_mod.HybridFastDecodeRunner)
        runner._gdn_commit_graph = None
        runner._gdn_commit_failed = False
        runner._gdn_commit_host_pack = None
        runner._gdn_commit_dev_pack = None
        runner._gdn_commit_ksz_offsets = {}
        runner._gdn_commit_ptr_bufs = ()
        runner._gdn_commit_batched = False
        runner.use_cuda_graph = True
        runner.device = fake_dev  # type: ignore[assignment]
        runner.gdn_state_fp8 = False
        runner._gdn_dual_fp8_fp32 = False
        runner._gdn_tape_cap = 16
        runner._gdn_state_mode = 0
        runner._gdn_rec_states = {}
        runner._gdn_ckpt_conv_states = {}
        runner._gdn_tape_qkv = {}
        runner._gdn_tape_a = {}
        runner._gdn_tape_b = {}
        runner._gdn_tape_qkv_raw = {}
        specs = []
        nk, nv = 2, 4
        dims = head_dims if head_dims is not None else [128] * len(ksz_per_layer)
        for i, (ksz, hd) in enumerate(zip(ksz_per_layer, dims)):
            qkv_dim = (nk * 2 + nv) * hd
            sp = hd_mod._GDNLayerSpec.__new__(hd_mod._GDNLayerSpec)
            sp.layer_idx = i
            sp.num_k_heads = nk
            sp.num_v_heads = nv
            sp.head_k_dim = hd
            sp.head_v_dim = hd
            sp.conv_dim = qkv_dim
            sp.conv_kernel_size = ksz
            sp.A_log = _FakeCudaTensor(real_torch.zeros((nv,), dtype=real_torch.float32), fake_dev)  # type: ignore[assignment]
            sp.dt_bias = _FakeCudaTensor(real_torch.zeros((nv,), dtype=real_torch.float32), fake_dev)  # type: ignore[assignment]
            specs.append(sp)
            runner._gdn_rec_states[i] = _FakeCudaTensor(
                real_torch.full((1, nv, hd, hd), float(i + 1), dtype=real_torch.float32), fake_dev
            )  # type: ignore[assignment]
            runner._gdn_ckpt_conv_states[i] = _FakeCudaTensor(
                real_torch.full((1, qkv_dim, ksz), float(i + 2), dtype=real_torch.bfloat16), fake_dev
            )  # type: ignore[assignment]
            runner._gdn_tape_qkv[i] = _FakeCudaTensor(
                real_torch.zeros((1, 16, qkv_dim), dtype=real_torch.bfloat16), fake_dev
            )  # type: ignore[assignment]
            runner._gdn_tape_a[i] = _FakeCudaTensor(
                real_torch.zeros((1, 16, nv), dtype=real_torch.bfloat16), fake_dev
            )  # type: ignore[assignment]
            runner._gdn_tape_b[i] = _FakeCudaTensor(
                real_torch.zeros((1, 16, nv), dtype=real_torch.bfloat16), fake_dev
            )  # type: ignore[assignment]
            runner._gdn_tape_qkv_raw[i] = _FakeCudaTensor(
                real_torch.zeros((1, 16, qkv_dim), dtype=real_torch.bfloat16), fake_dev
            )  # type: ignore[assignment]
        runner._specs = specs  # type: ignore[assignment]
        return runner

    batched_calls: list[tuple] = []
    per_layer_calls: list[tuple] = []

    def _fake_batched(*args: object) -> None:
        batched_calls.append(args)

    def _fake_per_layer(*args: object) -> None:
        per_layer_calls.append(args)

    fake_ext = types.SimpleNamespace(
        mate_cuda_gdn_treewy_commit_batched=_fake_batched,
        mate_cuda_gdn_treewy_commit=_fake_per_layer,
    )
    monkeypatch.setattr(hd_mod, "torch", _TorchProxy())
    monkeypatch.setattr(hd_mod.cuda_ext, "is_available", lambda: True)
    monkeypatch.setattr(hd_mod.cuda_ext, "get_cuda_ext", lambda: fake_ext)

    # Case 1: Uniform 128x128 layers -> must capture batched commit (2 warmups + 1 capture = 3 calls).
    runner = _make_stub_runner([4, 4])
    assert runner._ensure_gdn_commit_graph() is True
    assert runner._gdn_commit_batched is True
    assert len(runner._gdn_commit_ptr_bufs) == 8
    assert len(batched_calls) == 3
    assert len(per_layer_calls) == 0
    call0 = batched_calls[0]
    assert call0[0].tolist() == [runner._gdn_tape_qkv[i].data_ptr() for i in range(2)]
    assert call0[5].tolist() == [runner._gdn_rec_states[i].data_ptr() for i in range(2)]
    assert call0[8].tolist() == [runner._gdn_ckpt_conv_states[i].data_ptr() for i in range(2)]
    assert call0[9].tolist() == [runner._gdn_tape_qkv_raw[i].data_ptr() for i in range(2)]
    assert call0[10].tolist() == [0, 1, 2, 3]
    assert call0[11:24] == (16, 2, 4, 1024, 4, 0, 2, 2, 2, 0, 0, 0, 2)

    # Case 2: Non-uniform conv_kernel_size -> must fall back to per-layer loop.
    batched_calls.clear()
    per_layer_calls.clear()
    runner_het = _make_stub_runner([4, 6])
    assert runner_het._ensure_gdn_commit_graph() is True
    assert runner_het._gdn_commit_batched is False
    assert runner_het._gdn_commit_ptr_bufs == ()
    assert len(batched_calls) == 0
    assert len(per_layer_calls) == 6  # 2 layers * (2 warmups + 1 capture)

    # Case 3: Uniform layers but batched symbol absent -> clean per-layer fallback.
    batched_calls.clear()
    per_layer_calls.clear()
    monkeypatch.setattr(
        hd_mod.cuda_ext,
        "get_cuda_ext",
        lambda: types.SimpleNamespace(mate_cuda_gdn_treewy_commit=_fake_per_layer),
    )
    runner_legacy = _make_stub_runner([4, 4])
    assert runner_legacy._ensure_gdn_commit_graph() is True
    assert runner_legacy._gdn_commit_batched is False
    assert len(per_layer_calls) == 6


def test_round7_fused_gdn_tape_append_and_4tok_step4_symbols() -> None:
    _assert_cuda_file_clean(
        _GDN_CUH,
        (
            "append_tape_ab",
            "write_tape_qkv_opt",
            "append_tape_raw",
        ),
    )
    stripped_gdn = _assert_cuda_file_clean(
        _GDN_CU,
        (
            "append_tape_raw",
            "write_tape_qkv_opt",
            "append_tape_ab",
            "sh_buf + (rg * 4) * 128",
        ),
    )
    assert "if constexpr (MAX_M <= 16)" in stripped_gdn
    assert "if constexpr (!IS_H2_FP8 && MAX_M <= 16)" in stripped_gdn
    assert "for (int i0 = 0; i0 < m_tok; i0 += 4)" in stripped_gdn

    from mate.hybrid_decode import HybridFastDecodeRunner

    def _pybind_stub(*args: object) -> None:
        pass

    _pybind_stub.__doc__ = (
        "mate_cuda_conv1d_ring_verify_rollback(x_spec, ..., "
        "write_tape_qkv_opt: Optional[Tensor] = None, append_tape_raw: bool = False) -> Tensor"
    )
    assert HybridFastDecodeRunner._cuda_fn_supports_arg(_pybind_stub, "append_tape_raw") is True
    assert HybridFastDecodeRunner._cuda_fn_supports_arg(_pybind_stub, "append_tape_ab") is False

    def _py_fn(x: object, append_tape_ab: bool = False) -> None:
        pass

    assert HybridFastDecodeRunner._cuda_fn_supports_arg(_py_fn, "append_tape_ab") is True
    assert HybridFastDecodeRunner._cuda_fn_supports_arg(_py_fn, "append_tape_raw") is False
    assert HybridFastDecodeRunner._cuda_fn_supports_arg(None, "append_tape_ab") is False


def test_round8_dflash2_cuda_symbols_and_splitk8() -> None:
    _assert_cuda_file_clean(
        _SPEC_CUH,
        (
            "mate_cuda_gather_layer_taps",
        ),
    )
    stripped_spec = _assert_cuda_file_clean(
        _SPEC_CU,
        (
            "mate_cuda_gather_layer_taps",
            "gather_layer_taps_kernel",
            "int4_imma_prefer_l1_carveout_once",
            "cudaFuncAttributePreferredSharedMemoryCarveout",
        ),
    )
    assert (
        "__launch_bounds__(kInt4Threads, 4)" in stripped_spec
        or "__launch_bounds__(kInt4Threads, (EPI_MODE == 0) ? 4 : 2)" in stripped_spec
    )
    assert "split_k = 8;" in stripped_spec
    assert "if (split_k == 8)" in stripped_spec


def test_round8_gather_layer_taps_fallback_and_drafter_direct_observe() -> None:
    from mate.chat_drafters import DFlashHFConfig, HFDFlashDrafter
    from mate.cuda_ext._ops_spec import gather_layer_taps

    torch.manual_seed(42)
    n_taps = 5
    seq_len = 16
    hidden_dim = 32
    path_list = [0, 3, 7, 11]
    path_i32 = torch.tensor(path_list, dtype=torch.int32)
    path_i64 = torch.tensor(path_list, dtype=torch.long)

    for dt in (torch.float32, torch.bfloat16, torch.float16):
        taps = tuple(torch.randn((1, seq_len, hidden_dim), dtype=dt) for _ in range(n_taps))
        out_3d = torch.zeros((1, 8, n_taps * hidden_dim), dtype=dt)
        gather_layer_taps(taps, path_i32, len(path_list), out_3d)
        expected = torch.cat([t.index_select(1, path_i64) for t in taps], dim=-1)
        assert torch.equal(out_3d[:, : len(path_list), :], expected)
        assert torch.all(out_3d[:, len(path_list) :, :] == 0)

        out_2d = torch.zeros((8, n_taps * hidden_dim), dtype=dt)
        gather_layer_taps(taps, path_i32, len(path_list), out_2d)
        assert torch.equal(out_2d[: len(path_list), :], expected[0])

    # Zero n_keep must be a no-op.
    noop_buf = torch.full((1, 4, n_taps * hidden_dim), 7.0, dtype=torch.float32)
    taps_f32 = tuple(torch.randn((1, seq_len, hidden_dim), dtype=torch.float32) for _ in range(n_taps))
    gather_layer_taps(taps_f32, path_i32, 0, noop_buf)
    assert torch.all(noop_buf == 7.0)

    # Full HFDFlashDrafter parity between observe_direct_from_taps and observe_target_features.
    cfg = DFlashHFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        block_size=8,
        mask_token_id=0,
        target_layer_ids=(1, 3, 5),
        target_hidden_size=32,
        qk_norm=True,
        selector_rank=16,
        selector_top_k=8,
    )
    embed = torch.nn.Embedding(64, 64)
    lm_head = torch.nn.Linear(64, 64, bias=False)
    drafter_ref = HFDFlashDrafter(cfg, embed_tokens=embed, lm_head=lm_head, max_seq_len=64, dtype=torch.float32)
    drafter_dir = HFDFlashDrafter(cfg, embed_tokens=embed, lm_head=lm_head, max_seq_len=64, dtype=torch.float32)
    drafter_dir.load_state_dict(drafter_ref.state_dict())

    raw_taps = tuple(torch.randn((1, 12, 32), dtype=torch.float32) for _ in range(3))
    idx_list = [0, 2, 5, 9]
    idx_i64 = torch.tensor(idx_list, dtype=torch.long)
    idx_i32 = torch.tensor(idx_list, dtype=torch.int32)

    drafter_ref.observe_target_features(tuple(t.index_select(1, idx_i64) for t in raw_taps))
    assert drafter_dir.observe_direct_from_taps(raw_taps, idx_i32, len(idx_list)) is True
    assert drafter_dir.pending_len == len(idx_list)
    assert drafter_dir.seq_len == drafter_ref.seq_len

    tree_ref = drafter_ref.propose_tree_gpu(5, max_nodes=8, tree_temperature=1.25)
    tree_dir = drafter_dir.propose_tree_gpu(5, max_nodes=8, tree_temperature=1.25)
    assert tree_ref is not None and tree_dir is not None
    for tr, td in zip(tree_ref, tree_dir):
        assert torch.equal(tr, td)
    assert drafter_dir.pending_len == 0
    assert drafter_dir.cache_len == len(idx_list)

    # Next round: verify propose() path with direct buffer and crop/reset lifecycle.
    idx2 = [1, 4]
    drafter_ref.observe_target_features(tuple(t.index_select(1, torch.tensor(idx2)) for t in raw_taps))
    assert drafter_dir.observe_direct_from_taps(raw_taps, torch.tensor(idx2, dtype=torch.int32), 2) is True
    toks_ref, _, _ = drafter_ref.propose(7, max_k=4, temperature=0.0)
    toks_dir, _, _ = drafter_dir.propose(7, max_k=4, temperature=0.0)
    assert toks_dir == toks_ref
    assert drafter_dir.pending_len == 0

    # Verify crop trims direct pending buffer and reset clears it.
    assert drafter_dir.observe_direct_from_taps(raw_taps, idx_i32, 4) is True
    assert drafter_dir.pending_len == 4
    drafter_dir.crop(drafter_dir.cache_len + 2)
    assert drafter_dir.pending_len == 2
    # Overflowing block_size returns False cleanly without corrupting state.
    assert drafter_dir.observe_direct_from_taps(raw_taps, torch.arange(7, dtype=torch.int32), 7) is False
    assert drafter_dir.pending_len == 2
    # Mixing observe_target_features flushes direct buffer in order.
    drafter_dir.observe_target_features(tuple(t[:, :1, :] for t in raw_taps))
    assert drafter_dir.pending_len == 3
    assert drafter_dir._direct_ctx_len == 0
    drafter_dir.reset()
    assert drafter_dir.cache_len == 0 and drafter_dir.pending_len == 0 and drafter_dir._direct_ctx_len == 0


def test_round8_dflash_fused_kv_proj_q4_parity() -> None:
    from mate.chat_drafters import DFlashHFConfig, HFDFlashDrafter
    from mate.speculative import Int4MtpLinear

    torch.manual_seed(123)
    for use_bias in (False, True):
        cfg = DFlashHFConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=128,
            block_size=8,
            mask_token_id=0,
            target_layer_ids=(0, 2),
            target_hidden_size=64,
            attention_bias=use_bias,
            qk_norm=True,
        )
        embed = torch.nn.Embedding(128, 128)
        lm_head = torch.nn.Linear(128, 128, bias=False)
        bf16_drafter = HFDFlashDrafter(
            cfg, embed_tokens=embed, lm_head=lm_head, max_seq_len=64, dtype=torch.bfloat16
        )
        # Before quantize_int4_, state_dict must not include kv_proj_q4 keys.
        sd = bf16_drafter.state_dict()
        assert not any("kv_proj_q4" in k for k in sd)

        q4_drafter = HFDFlashDrafter(
            cfg, embed_tokens=embed, lm_head=lm_head, max_seq_len=64, dtype=torch.bfloat16
        )
        q4_drafter.load_state_dict(sd)
        q4_drafter.quantize_int4_(group_size=32, quantize_lm_head=False)

        for layer in q4_drafter.layers:
            attn = layer.self_attn
            assert isinstance(attn.kv_proj_q4, Int4MtpLinear)
            assert attn.kv_proj_q4.out_features == 2 * attn._kv_out_dim
            assert isinstance(attn.k_proj, torch.nn.Identity)
            assert isinstance(attn.v_proj, torch.nn.Identity)

        # Direct attention forward + forward_static parity against BF16 reference.
        attn_ref = bf16_drafter.layers[0].self_attn
        attn_q4 = q4_drafter.layers[0].self_attn
        h_norm = torch.randn((1, 8, 128), dtype=torch.bfloat16)
        ctx = torch.randn((1, 4, 128), dtype=torch.bfloat16)
        cos_k = bf16_drafter._cos_cache[:12].view(1, 1, 12, 32)
        sin_k = bf16_drafter._sin_cache[:12].view(1, 1, 12, 32)
        cos_q = cos_k[:, :, 4:, :]
        sin_q = sin_k[:, :, 4:, :]
        kc_ref = torch.zeros((1, 2, 32, 32), dtype=torch.bfloat16)
        vc_ref = torch.zeros((1, 2, 32, 32), dtype=torch.bfloat16)
        kc_q4 = torch.zeros((1, 2, 32, 32), dtype=torch.bfloat16)
        vc_q4 = torch.zeros((1, 2, 32, 32), dtype=torch.bfloat16)

        with torch.no_grad():
            y_ref = attn_ref(
                h_norm,
                ctx,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                k_cache=kc_ref,
                v_cache=vc_ref,
                cache_len=0,
            )
            y_q4 = attn_q4(
                h_norm,
                ctx,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                k_cache=kc_q4,
                v_cache=vc_q4,
                cache_len=0,
            )
        cos_sim = torch.nn.functional.cosine_similarity(
            y_ref.float().reshape(-1), y_q4.float().reshape(-1), dim=0
        ).item()
        assert cos_sim > 0.96, f"fused kv_proj_q4 attention cosine similarity too low: {cos_sim}"

        # Verify forward_static matches forward with fused kv_proj_q4.
        ctx_pad = torch.zeros((1, 8, 128), dtype=torch.bfloat16)
        ctx_pad[:, :4, :].copy_(ctx)
        state_i32 = torch.tensor([0, 4], dtype=torch.int32)
        kc_st = torch.zeros((1, 2, 32, 32), dtype=torch.bfloat16)
        vc_st = torch.zeros((1, 2, 32, 32), dtype=torch.bfloat16)
        with torch.no_grad():
            y_st = attn_q4.forward_static(
                h_norm,
                ctx_pad,
                cos_cache=q4_drafter._cos_cache,
                sin_cache=q4_drafter._sin_cache,
                k_cache=kc_st,
                v_cache=vc_st,
                state_i32=state_i32,
                max_ctx=8,
            )
        assert torch.allclose(y_st.float(), y_q4.float(), atol=2e-2, rtol=2e-2)


def test_round8_int4_scratch_workspace_splitk8_sizing() -> None:
    from mate.cuda_ext._ops_spec import INT4_EPI_LINEAR
    from mate.speculative import Int4ScratchWorkspace

    ws_default = Int4ScratchWorkspace(torch.device("cpu"))
    assert ws_default.cta_vals.numel() >= 8 * 16 * 5120
    assert ws_default.cta_vals.numel() >= 8 * 16 * 8192

    ws_small = Int4ScratchWorkspace(torch.device("cpu"), init_m=4, init_k_pad=512, init_vocab=256)
    init_elems = ws_small.cta_vals.numel()
    assert init_elems < 8 * 16 * 5120
    ws_small.ensure(16, 5120, 128, 5120, INT4_EPI_LINEAR)
    assert ws_small.cta_vals.numel() >= 8 * 16 * 5120
    assert len(ws_small._retired) >= 1

    # Verify get_buffers returns sufficiently sized cta_vals for DFlash2 small-N shapes.
    for m_val, n_val in ((16, 5120), (16, 4096), (32, 2048)):
        _, _, _, c_vals, c_idx = ws_default.get_buffers(m_val, 5120, 128, n_val, INT4_EPI_LINEAR)
        assert c_vals is not None
        assert c_idx is None
        assert c_vals.numel() >= 8 * m_val * n_val


def test_round9_cuda_syntax_and_symbols() -> None:
    _assert_cuda_file_clean(
        _SPEC_CUH,
        (
            "mate_cuda_int4_rescore_topk",
            "mate_cuda_rmsnorm",
            "mate_cuda_tree_accept",
        ),
    )
    stripped_cu = _assert_cuda_file_clean(
        _SPEC_CU,
        (
            "int4_topk_radix_stage2_kernel",
            "int4_rescore_stage1_kernel",
            "int4_rescore_topk_stage2_kernel",
            "mate_cuda_int4_rescore_topk",
            "rmsnorm_warp_kernel",
            "rmsnorm_block_kernel",
            "mate_cuda_rmsnorm",
            "tree_accept_kernel",
            "mate_cuda_tree_accept",
        ),
    )
    assert "sh_x[" not in stripped_cu


@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [73, 128, 517, 5120])
@pytest.mark.parametrize("weight_offset", [0.0, 1.0])
def test_rmsnorm_dtypes_dims_weight_offset_and_module(
    x_dtype: torch.dtype, dim: int, weight_offset: float
) -> None:
    from mate.chat_drafters import _RMSNorm
    from mate.cuda_ext._ops_spec import has_rmsnorm_op, rmsnorm

    assert isinstance(has_rmsnorm_op(), bool)
    gen = torch.Generator()
    gen.manual_seed(20261202 + dim)
    shape = (1, 4, 2, dim) if dim <= 128 else (1, 5, dim)
    x = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype=x_dtype)
    # Deliberately mix float32 weight with bf16/fp16 activations.
    w = torch.randn((dim,), generator=gen, dtype=torch.float32)
    eps = 1e-6

    xf = x.to(torch.float32)
    ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (w + weight_offset)).to(
        dtype=x_dtype
    )

    out = rmsnorm(x, w, eps=eps, weight_offset=weight_offset)
    assert out.shape == x.shape and out.dtype == x_dtype
    tol = 2e-2 if x_dtype == torch.bfloat16 else (5e-3 if x_dtype == torch.float16 else 1e-5)
    assert torch.allclose(out.float(), ref.float(), atol=tol, rtol=tol)

    # In-place aliasing out=x must match identically.
    x_inplace = x.clone()
    ret_in = rmsnorm(x_inplace, w, eps=eps, weight_offset=weight_offset, out=x_inplace)
    assert ret_in is x_inplace
    assert torch.equal(x_inplace, out)

    # _RMSNorm module integration.
    mod = _RMSNorm(dim, eps=eps, weight_offset=weight_offset)
    with torch.no_grad():
        mod.weight.copy_(w)
    y_mod = mod(x)
    assert y_mod.shape == x.shape and y_mod.dtype == x_dtype
    assert torch.allclose(y_mod.float(), ref.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("k_dim", [128, 100])
def test_int4_gemm_topk_screen_and_rescore_topk_exact(
    x_dtype: torch.dtype, group_size: int, k_dim: int
) -> None:
    from mate.cuda_ext._ops_spec import (
        INT4_EPI_TOPK16,
        has_int4_rescore_topk_op,
        int4_gemm,
        int4_rescore_topk,
        pack_int4_half_split,
        unpack_int4_half_split,
    )

    assert isinstance(has_int4_rescore_topk_op(), bool)
    gen = torch.Generator()
    gen.manual_seed(31415 + group_size + k_dim)
    m, vocab, valid_vocab = 5, 320, 290
    softcap = 20.0

    w_raw = torch.randn((vocab, k_dim), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    bias = (torch.randn((vocab,), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    qw, qs, eff_g = pack_int4_half_split(w_raw, group_size=group_size)
    x = torch.randn((m, k_dim), generator=gen, dtype=torch.float32).to(dtype=x_dtype)

    # Exercise wide top_k=64 screening through int4_gemm.
    s_vals, s_idx = int4_gemm(
        x,
        qw,
        qs,
        eff_g,
        bias=bias,
        softcap=0.0,
        epilogue_mode=INT4_EPI_TOPK16,
        valid_vocab_size=valid_vocab,
        top_k=64,
    )
    assert s_vals.shape == (m, 64) and s_idx.shape == (m, 64)
    assert int(s_idx.min().item()) >= 0 and int(s_idx.max().item()) < valid_vocab

    # Full dequantized reference over selected candidates.
    w_deq = unpack_int4_half_split(qw, qs, k_dim, eff_g, dtype=torch.float32)
    full_logits = x.to(torch.float32) @ w_deq.t() + bias.to(torch.float32)
    full_logits = torch.tanh(full_logits / softcap) * softcap
    full_logits[:, valid_vocab:] = float("-inf")

    # Inject duplicate, negative, and out-of-valid-vocab IDs into cand_ids to verify dedup & masking.
    cand = s_idx.clone()
    cand[:, 1] = cand[:, 0]
    cand[:, 2] = -1
    cand[:, 3] = valid_vocab + 5

    scratch_s = torch.empty((m, 64), dtype=torch.float32)
    scratch_i = torch.empty((m, 64), dtype=torch.int64)
    out_v = torch.empty((m, 8), dtype=torch.float32)
    out_i = torch.empty((m, 8), dtype=torch.int64)
    ret_v, ret_i = int4_rescore_topk(
        x,
        qw,
        qs,
        eff_g,
        cand,
        bias=bias,
        valid_vocab_size=valid_vocab,
        softcap=softcap,
        top_k=8,
        scratch_scores=scratch_s,
        scratch_ids=scratch_i,
        out_vals=out_v,
        out_idx=out_i,
    )
    assert ret_v is out_v and ret_i is out_i

    for row in range(m):
        uniq_valid = sorted({int(t) for t in cand[row].tolist() if 0 <= int(t) < valid_vocab})
        expected = sorted(
            ((float(full_logits[row, tid].item()), tid) for tid in uniq_valid),
            key=lambda p: (-p[0], p[1]),
        )[:8]
        exp_ids = [p[1] for p in expected]
        exp_vals = [p[0] for p in expected]
        assert out_i[row].tolist() == exp_ids
        assert torch.allclose(
            out_v[row], torch.tensor(exp_vals, dtype=torch.float32), atol=1e-4, rtol=1e-4
        )
        # Ensure deduplication: no duplicate IDs in top-8.
        assert len(set(out_i[row].tolist())) == 8


def test_screened_int4_draft_head_chunked_svd_recall_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mate.chat_drafters import (
        DFlashHFConfig,
        HFDFlashDrafter,
        ScreenedInt4DraftHead,
        _resolve_draft_head_svd_rank,
    )
    from mate.speculative import Int4MtpLinear

    # Env resolution checks (opt-in default 0; explicit rank enables when V>=65536, K>=2048).
    monkeypatch.delenv("MATE_DRAFT_HEAD_SVD_RANK", raising=False)
    assert _resolve_draft_head_svd_rank(248320, 5120) == 0
    monkeypatch.setenv("MATE_DRAFT_HEAD_SVD_RANK", "384")
    assert _resolve_draft_head_svd_rank(248320, 5120) == 384
    assert _resolve_draft_head_svd_rank(32000, 5120) == 0
    assert _resolve_draft_head_svd_rank(248320, 1024) == 0
    monkeypatch.setenv("MATE_DRAFT_HEAD_SVD_RANK", "256")
    assert _resolve_draft_head_svd_rank(248320, 5120) == 256
    monkeypatch.setenv("MATE_DRAFT_HEAD_SVD_RANK", "0")
    assert _resolve_draft_head_svd_rank(248320, 5120) == 0
    monkeypatch.delenv("MATE_DRAFT_HEAD_SVD_RANK", raising=False)

    # Realistic power-law lm_head spectrum (V=4096, K=512 -> fast on CPU, multi-chunk SVD).
    gen = torch.Generator()
    gen.manual_seed(20261209)
    vocab, k_dim, svd_rank, screen_k = 4096, 512, 96, 64
    q_r, _ = torch.linalg.qr(torch.randn((k_dim, k_dim), generator=gen, dtype=torch.float32))
    sigma = torch.arange(1, k_dim + 1, dtype=torch.float32).pow(-0.50)
    w_f32 = (torch.randn((vocab, k_dim), generator=gen, dtype=torch.float32) / math.sqrt(vocab))
    w_f32 = (w_f32 * sigma.unsqueeze(0)) @ q_r.t()
    w_f32 = w_f32 / w_f32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    w_bf16 = w_f32.to(torch.bfloat16)
    bias = (torch.randn((vocab,), generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16)

    head = ScreenedInt4DraftHead.from_weight(
        w_bf16,
        bias,
        group_size=128,
        svd_rank=svd_rank,
        screen_k=screen_k,
        screen_group_size=32,
        chunk_rows=512,
        power_iters=2,
    )
    assert head.svd_rank == svd_rank
    assert head.screen_q4.in_features == svd_rank
    assert head.screen_q4.out_features == vocab
    assert head.qweight is head.full_q4.qweight

    # Construct 32 realistic LLM hidden states (tested in two M=16 batches).
    w_full_deq = head.full_q4.dequantize(dtype=torch.float32)
    top1_hits = 0
    top16_hits = 0
    total_rows = 32
    target_ids = torch.randint(0, vocab, (total_rows,), generator=gen)
    h_rows = []
    for i in range(total_rows):
        r0 = int(target_ids[i].item())
        r1 = (r0 + 11) % vocab
        r2 = (r0 + 23) % vocab
        bg = (torch.randn((k_dim,), generator=gen) * sigma) @ q_r.t()
        bg = bg / bg.norm().clamp_min(1e-6)
        h_rows.append(3.5 * w_f32[r0] + 2.5 * w_f32[r1] + 2.0 * w_f32[r2] + 2.5 * bg)
    h_all = torch.stack(h_rows, dim=0).to(torch.bfloat16)

    for b0 in range(0, total_rows, 16):
        h_batch = h_all[b0 : b0 + 16]
        vals_s, idx_s = head.forward_topk(h_batch, k=16, softcap=30.0)
        argm_s = head.forward_argmax(h_batch, softcap=30.0)
        assert torch.equal(argm_s, idx_s[:, 0])
        assert vals_s.shape == (16, 16) and idx_s.shape == (16, 16)

        exact_lg = h_batch.to(torch.float32) @ w_full_deq.t() + bias.to(torch.float32)
        exact_lg = torch.tanh(exact_lg / 30.0) * 30.0
        exact_top1 = exact_lg.argmax(dim=-1)
        exact_top16 = exact_lg.topk(16, dim=-1).indices

        top1_hits += int((idx_s[:, 0] == exact_top1).sum().item())
        for j in range(16):
            top16_hits += len(set(idx_s[j].tolist()) & set(exact_top16[j].tolist()))

    top1_recall = top1_hits / float(total_rows)
    top16_recall = top16_hits / float(total_rows * 16)
    assert top1_recall >= 0.99, f"ScreenedInt4DraftHead top-1 recall too low: {top1_recall:.3f}"
    assert top16_recall >= 0.95, f"ScreenedInt4DraftHead top-16 recall too low: {top16_recall:.3f}"

    # Verify from_int4_linear shares full_q4 without duplicating full weights.
    head_from_q4 = ScreenedInt4DraftHead.from_int4_linear(
        head.full_q4,
        svd_rank=svd_rank,
        screen_k=screen_k,
        screen_group_size=32,
        chunk_rows=512,
    )
    assert head_from_q4.full_q4 is head.full_q4
    v_q4, i_q4 = head_from_q4.forward_topk(h_all[:4], k=8)
    assert v_q4.shape == (4, 8) and i_q4.shape == (4, 8)

    # Verify HFDFlashDrafter.quantize_int4_ quantizes DFlash2 aux conv & selector projections.
    cfg = DFlashHFConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        block_size=8,
        mask_token_id=0,
        target_layer_ids=(0, 1),
        conv_kernel_size=3,
        conv_group_size=32,
        selector_rank=32,
        selector_top_k=8,
    )
    embed = torch.nn.Embedding(256, 128)
    lm_head = torch.nn.Linear(128, 256, bias=False)
    monkeypatch.delenv("MATE_DFLASH_INT4_AUX", raising=False)
    drafter_def = HFDFlashDrafter(cfg, embed_tokens=embed, lm_head=lm_head, max_seq_len=64, dtype=torch.bfloat16)
    drafter_def.quantize_int4_(group_size=32, quantize_lm_head=False)
    assert drafter_def.layers[0].attention_conv is not None
    assert isinstance(drafter_def.layers[0].attention_conv.kernel_projection, torch.nn.Linear)

    monkeypatch.setenv("MATE_DFLASH_INT4_AUX", "1")
    drafter = HFDFlashDrafter(cfg, embed_tokens=embed, lm_head=lm_head, max_seq_len=64, dtype=torch.bfloat16)
    drafter.quantize_int4_(group_size=32, quantize_lm_head=False)
    for layer in drafter.layers:
        assert layer.attention_conv is not None and layer.mlp_conv is not None
        assert isinstance(layer.attention_conv.kernel_projection, Int4MtpLinear)
        assert isinstance(layer.mlp_conv.kernel_projection, Int4MtpLinear)
    assert drafter.candidate_selector is not None
    assert isinstance(drafter.candidate_selector.hidden_projection, Int4MtpLinear)
    monkeypatch.delenv("MATE_DFLASH_INT4_AUX", raising=False)


def _ref_hybrid_decode_tree_walk(
    tok_list: list[int], par_list: list[int], argm_list: list[int]
) -> tuple[list[int], list[int], list[int]]:
    """Exact copy of hybrid_decode.py lines 12425-12447 for bit-exact parity testing."""
    m_t = len(tok_list)
    children_of: list[list[int]] = [[] for _ in range(m_t)]
    for c_idx in range(1, m_t):
        p_idx = int(par_list[c_idx])
        if 0 <= p_idx < c_idx:
            children_of[p_idx].append(c_idx)
    acc_idx: list[int] = [0]
    emitted: list[int] = []
    cur_node = 0
    while True:
        pred_tok = int(argm_list[cur_node])
        matched_child = -1
        for c_idx in children_of[cur_node]:
            if int(tok_list[c_idx]) == pred_tok:
                matched_child = c_idx
                break
        emitted.append(pred_tok)
        if matched_child >= 0:
            acc_idx.append(matched_child)
            cur_node = matched_child
        else:
            break
    n_keep = len(acc_idx)
    n_acc = n_keep - 1
    next_tok = emitted[-1]
    return acc_idx, emitted, [n_keep, n_acc, next_tok]


@pytest.mark.parametrize("tok_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("par_dtype", [torch.int32, torch.int64])
def test_tree_accept_exact_parity_with_hybrid_decode_walk(
    tok_dtype: torch.dtype, par_dtype: torch.dtype
) -> None:
    from mate.cuda_ext._ops_spec import has_tree_accept_op, tree_accept

    assert isinstance(has_tree_accept_op(), bool)

    # 1. Single-node tree (m_tok = 1).
    acc1, emit1, meta1 = tree_accept(
        torch.tensor([42], dtype=tok_dtype),
        torch.tensor([-1], dtype=par_dtype),
        torch.tensor([99], dtype=tok_dtype),
        m_tok=1,
    )
    assert acc1.tolist() == [0]
    assert emit1.tolist() == [99]
    assert meta1.tolist() == [1, 0, 99]

    # 2. Branching tree with duplicate sibling token (lowest c_idx must win) + invalid parent guard.
    # Tree: 0 -> {1 (tok 10), 2 (tok 10), 3 (tok 20)}; 1 -> {4 (tok 30)}; 2 -> {5 (tok 40)}; 6 has bad parent 9.
    toks = [5, 10, 10, 20, 30, 40, 10]
    pars = [-1, 0, 0, 0, 1, 2, 9]
    argm = [10, 30, 40, 77, 88, 99, 11]
    exp_acc, exp_emit, exp_meta = _ref_hybrid_decode_tree_walk(toks, pars, argm)
    assert exp_acc == [0, 1, 4]
    assert exp_emit == [10, 30, 88]
    assert exp_meta == [3, 2, 88]

    buf_acc = torch.empty((len(toks),), dtype=torch.int32)
    buf_emit = torch.empty((len(toks),), dtype=torch.int64)
    buf_meta = torch.empty((3,), dtype=torch.int64)
    r_acc, r_emit, r_meta = tree_accept(
        torch.tensor(toks, dtype=tok_dtype),
        torch.tensor(pars, dtype=par_dtype),
        torch.tensor(argm, dtype=tok_dtype),
        m_tok=len(toks),
        out_acc_path_i32=buf_acc,
        out_emitted_i64=buf_emit,
        out_meta_i64=buf_meta,
    )
    assert r_acc is buf_acc and r_emit is buf_emit and r_meta is buf_meta
    assert buf_meta.tolist() == exp_meta
    n_keep = exp_meta[0]
    assert buf_acc[:n_keep].tolist() == exp_acc
    assert buf_acc[n_keep:].tolist() == [-1] * (len(toks) - n_keep)
    assert buf_emit[:n_keep].tolist() == exp_emit
    assert buf_emit[n_keep:].tolist() == [-1] * (len(toks) - n_keep)

    # 3. Full-depth 16-node chain acceptance (m_tok = 16, n_keep = 16, n_acc = 15).
    chain_toks = list(range(100, 116))
    chain_pars = [-1] + list(range(0, 15))
    chain_argm = list(range(101, 116)) + [999]
    exp_acc_c, exp_emit_c, exp_meta_c = _ref_hybrid_decode_tree_walk(
        chain_toks, chain_pars, chain_argm
    )
    a_c, e_c, m_c = tree_accept(
        torch.tensor(chain_toks, dtype=tok_dtype),
        torch.tensor(chain_pars, dtype=par_dtype),
        torch.tensor(chain_argm, dtype=tok_dtype),
        m_tok=16,
    )
    assert m_c.tolist() == exp_meta_c == [16, 15, 999]
    assert a_c.tolist() == exp_acc_c == list(range(16))
    assert e_c.tolist() == exp_emit_c == chain_argm

    # 4. 100 randomized trees parity check.
    rng = random.Random(20261202)
    for _ in range(100):
        m_t = rng.randint(1, 16)
        r_toks = [rng.randint(0, 6) for _ in range(m_t)]
        r_pars = [-1] + [rng.randint(-1, c) for c in range(1, m_t)]
        r_argm = [rng.randint(0, 6) for _ in range(m_t)]
        ea, ee, em = _ref_hybrid_decode_tree_walk(r_toks, r_pars, r_argm)
        ga, ge, gm = tree_accept(
            torch.tensor(r_toks, dtype=tok_dtype),
            torch.tensor(r_pars, dtype=par_dtype),
            torch.tensor(r_argm, dtype=tok_dtype),
            m_tok=m_t,
        )
        assert gm.tolist() == em
        nk = em[0]
        assert ga[:nk].tolist() == ea
        assert ge[:nk].tolist() == ee
        assert ga[nk:].tolist() == [-1] * (m_t - nk)
        assert ge[nk:].tolist() == [-1] * (m_t - nk)


def test_resolve_draft_core_vocab_size_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from mate.chat_drafters import _resolve_draft_core_vocab_size

    monkeypatch.delenv("MATE_DRAFT_CORE_VOCAB", raising=False)
    assert _resolve_draft_core_vocab_size(32000) == 0
    assert _resolve_draft_core_vocab_size(110000) == 0
    assert _resolve_draft_core_vocab_size(110001) == 98304
    assert _resolve_draft_core_vocab_size(128256) == 98304
    assert _resolve_draft_core_vocab_size(151936) == 98304
    assert _resolve_draft_core_vocab_size(248320) == 98304
    assert _resolve_draft_core_vocab_size(256000) == 98304

    for off_val in ("0", "false", "False", "off", "OFF", "none"):
        monkeypatch.setenv("MATE_DRAFT_CORE_VOCAB", off_val)
        assert _resolve_draft_core_vocab_size(248320) == 0

    monkeypatch.setenv("MATE_DRAFT_CORE_VOCAB", "65536")
    assert _resolve_draft_core_vocab_size(151936) == 65536
    assert _resolve_draft_core_vocab_size(65536) == 0
    assert _resolve_draft_core_vocab_size(32000) == 0

    monkeypatch.setenv("MATE_DRAFT_CORE_VOCAB", "not_a_number")
    assert _resolve_draft_core_vocab_size(248320) == 98304
    assert _resolve_draft_core_vocab_size(64000) == 0


def test_int4_mtp_linear_prune_core_vocab_parity_d2t_and_full_q4() -> None:
    from mate.chat_drafters import Int4MtpLinear
    from mate.cuda_ext._ops_spec import INT4_EPI_TOPK16, int4_gemm

    gen = torch.Generator()
    gen.manual_seed(20261203)
    vocab, hidden = 256, 128
    weight = (torch.randn((vocab, hidden), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    bias = (torch.randn((vocab,), generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    full_q4 = Int4MtpLinear.from_weight(weight, bias, group_size=64)

    # 1. Identity prefix slice (no high extras -> d2t is None and zero-copy view).
    pruned_id = full_q4.prune_core_vocab(64)
    assert pruned_id.out_features == 64
    assert pruned_id.d2t is None
    assert pruned_id.full_q4 is full_q4
    assert pruned_id.qweight.data_ptr() == full_q4.qweight.data_ptr()
    assert pruned_id.qscale.data_ptr() == full_q4.qscale.data_ptr()

    # 2. High special/EOS IDs + boundary ID that shifts prefix_len (fixed-point test).
    # V_core = 64, extras = [5, 61, 150, 240, 255]:
    # 61 must remain included alongside [150, 240, 255] -> prefix [0..59] (60 rows) + [61, 150, 240, 255].
    extras = [255, 5, 150, 61, 240, 255, -1, 999]
    pruned = full_q4.prune_core_vocab(64, extra_token_ids=extras)
    assert pruned.out_features == 64
    assert pruned.full_q4 is full_q4
    assert pruned.d2t is not None
    expected_keep = list(range(60)) + [61, 150, 240, 255]
    actual_keep = (torch.arange(64, dtype=torch.int64) + pruned.d2t).tolist()
    assert actual_keep == expected_keep

    # Exact logit parity across all kept rows against full_q4.
    x = torch.randn((4, hidden), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    full_logits = full_q4.forward(x).to(torch.float32)
    pruned_logits = pruned.forward(x).to(torch.float32)
    keep_t = torch.tensor(expected_keep, dtype=torch.long)
    assert torch.allclose(pruned_logits, full_logits[:, keep_t], atol=1e-5, rtol=1e-5)

    # Force high special tokens (240 and 255) to win top-1 and top-2; verify argmax + topk d2t remapping.
    x_eos = torch.stack(
        [
            weight[240].to(torch.float32),
            weight[255].to(torch.float32),
            weight[61].to(torch.float32),
            weight[12].to(torch.float32),
        ],
        dim=0,
    ).to(torch.bfloat16)
    x_eos_logits = full_q4.forward(x_eos).to(torch.float32)[:, keep_t]
    exp_vals, exp_local_idx = torch.topk(x_eos_logits, 4, dim=-1, largest=True, sorted=True)
    exp_global_idx = keep_t[exp_local_idx]

    got_argmax = pruned.forward_argmax(x_eos, valid_vocab_size=vocab)
    assert got_argmax.tolist() == exp_global_idx[:, 0].tolist()
    assert got_argmax[0].item() == 240
    assert got_argmax[1].item() == 255
    assert got_argmax[2].item() == 61

    got_vals, got_idx = pruned.forward_topk(x_eos, k=4, valid_vocab_size=vocab)
    assert torch.allclose(got_vals, exp_vals, atol=1e-4, rtol=1e-4)
    assert got_idx.tolist() == exp_global_idx.tolist()

    # Direct int4_gemm INT4_EPI_TOPK16 with d2t matches exact fp32 reference over kept rows.
    from mate.cuda_ext._ops_spec import _int4_gemm_ref_logits

    ref_f32_full = _int4_gemm_ref_logits(
        x_eos, full_q4.qweight, full_q4.qscale, full_q4.group_size, full_q4.bias, 0.0
    )
    exp_f32_vals, exp_f32_local = torch.topk(ref_f32_full[:, keep_t], 4, dim=-1, largest=True, sorted=True)
    exp_f32_global = keep_t[exp_f32_local]
    g_vals, g_idx = int4_gemm(
        x_eos,
        pruned.qweight,
        pruned.qscale,
        pruned.group_size,
        bias=pruned.bias,
        epilogue_mode=INT4_EPI_TOPK16,
        valid_vocab_size=vocab,
        top_k=4,
        d2t=pruned.d2t,
    )
    assert torch.allclose(g_vals, exp_f32_vals, atol=1e-5, rtol=1e-5)
    assert g_idx.tolist() == exp_f32_global.tolist()

    # from_weight_core_vocab helper and .to(...) preservation.
    pruned2 = Int4MtpLinear.from_weight_core_vocab(
        weight, bias, group_size=64, core_vocab_size=64, extra_token_ids=[240, 255]
    )
    assert pruned2.out_features == 64
    assert pruned2.d2t is not None
    assert pruned2.full_q4.out_features == vocab
    moved = pruned2.to(device="cpu")
    assert moved.d2t is not None and moved.d2t.device.type == "cpu"
    assert moved.full_q4.qweight.device.type == "cpu"


def test_tree_accept_packed_and_n_keep_dev_plumbing(monkeypatch: pytest.MonkeyPatch) -> None:
    import mate.cuda_ext._ops_gdn as ops_gdn
    import mate.cuda_ext._ops_spec as ops_spec

    # 1. CPU fallback populates out_packed_i64 and out_n_keep_i32 identically to meta/emitted/acc_path.
    toks = torch.tensor([5, 10, 10, 20, 30, 40, 10], dtype=torch.int64)
    pars = torch.tensor([-1, 0, 0, 0, 1, 2, 9], dtype=torch.int32)
    argm = torch.tensor([10, 30, 40, 77, 88, 99, 11], dtype=torch.int64)
    m_t = len(toks)
    acc = torch.empty((m_t,), dtype=torch.int32)
    emit = torch.empty((m_t,), dtype=torch.int64)
    meta = torch.empty((3,), dtype=torch.int64)
    packed = torch.empty((3 + 2 * m_t,), dtype=torch.int64)
    n_keep_i32 = torch.empty((1,), dtype=torch.int32)

    ops_spec.tree_accept(
        toks,
        pars,
        argm,
        m_t,
        out_acc_path_i32=acc,
        out_emitted_i64=emit,
        out_meta_i64=meta,
        out_packed_i64=packed,
        out_n_keep_i32=n_keep_i32,
    )
    assert meta.tolist() == [3, 2, 88]
    assert int(n_keep_i32[0].item()) == 3
    assert packed[:3].tolist() == meta.tolist()
    assert packed[3 : 3 + m_t].tolist() == emit.tolist()
    assert packed[3 + m_t : 3 + 2 * m_t].tolist() == acc.tolist()

    # 2. gather_layer_taps respects n_keep_dev upper bound and leaves tail slots untouched.
    taps = (
        torch.arange(4 * 3, dtype=torch.float32).view(1, 4, 3),
        torch.arange(100, 100 + 4 * 3, dtype=torch.float32).view(1, 4, 3),
    )
    path_idx = torch.tensor([0, 3, -1, -1], dtype=torch.int32)
    n_keep_dev = torch.tensor([2], dtype=torch.int32)
    out_buf = torch.full((1, 4, 6), -99.0, dtype=torch.float32)
    ops_spec.gather_layer_taps(taps, path_idx, 4, out_buf, n_keep_dev=n_keep_dev)
    assert torch.equal(out_buf[0, 0, :3], taps[0][0, 0])
    assert torch.equal(out_buf[0, 0, 3:], taps[1][0, 0])
    assert torch.equal(out_buf[0, 1, :3], taps[0][0, 3])
    assert torch.equal(out_buf[0, 1, 3:], taps[1][0, 3])
    assert torch.all(out_buf[0, 2:] == -99.0)

    # 3. r4kv_compact_batched and gdn_treewy_commit_batched only pass n_keep_dev when provided.
    recorded_r4: list[dict[str, object]] = []
    recorded_gdn: list[dict[str, object]] = []

    class _DummyExt:
        def mate_cuda_r4kv_compact_batched(self, *args: object, **kwargs: object) -> None:
            recorded_r4.append({"n_args": len(args), "kwargs": dict(kwargs)})

        def mate_cuda_gdn_treewy_commit_batched(self, *args: object, **kwargs: object) -> None:
            recorded_gdn.append({"n_args": len(args), "kwargs": dict(kwargs)})

    dummy_ext = _DummyExt()
    monkeypatch.setattr(ops_spec, "get_cuda_ext", lambda: dummy_ext)
    monkeypatch.setattr(ops_gdn, "get_cuda_ext", lambda: dummy_ext)

    z_i64 = torch.zeros((1,), dtype=torch.int64)
    z_i32 = torch.zeros((4,), dtype=torch.int32)
    ops_spec.r4kv_compact_batched(z_i64, z_i64, z_i64, z_i64, z_i32, 0, 16, 2, 32, 8, 1, 2)
    ops_spec.r4kv_compact_batched(
        z_i64, z_i64, z_i64, z_i64, z_i32, 0, 16, 2, 32, 8, 1, 2, n_keep_dev=n_keep_dev
    )
    assert recorded_r4[0]["kwargs"] == {}
    assert recorded_r4[1]["kwargs"] == {"n_keep_dev": n_keep_dev}

    ops_gdn.gdn_treewy_commit_batched(
        z_i64, z_i64, z_i64, z_i64, z_i64, z_i64, None, z_i32, None, None, None,
        16, 2, 4, 1024, 4, 0, 2, 2, 2, 0, 0,
    )
    ops_gdn.gdn_treewy_commit_batched(
        z_i64, z_i64, z_i64, z_i64, z_i64, z_i64, None, z_i32, None, None, None,
        16, 2, 4, 1024, 4, 0, 2, 2, 2, 0, 0, n_keep_dev=n_keep_dev,
    )
    assert recorded_gdn[0]["kwargs"] == {}
    assert recorded_gdn[1]["kwargs"] == {"n_keep_dev": n_keep_dev}
