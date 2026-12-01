"""Unit tests for S3: Bit-Exact Screened BF16 lm_head."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mate.screened_lm_head import ScreenedBF16LMHead, build_screened_bf16_index


def _make_bf16_linear(
    vocab_size: int,
    hidden_size: int,
    *,
    bias: bool = False,
    seed: int = 42,
    heavy_tailed: bool = False,
) -> nn.Linear:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lin = nn.Linear(hidden_size, vocab_size, bias=bias, dtype=torch.bfloat16)
    with torch.no_grad():
        w = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.float32) * 0.04
        if heavy_tailed:
            # Simulate realistic LLM lm_head: frequency-correlated norms + outlier channels.
            row_scales = torch.exp(
                torch.randn((vocab_size, 1), generator=gen, dtype=torch.float32) * 0.35
            )
            col_scales = torch.ones((1, hidden_size), dtype=torch.float32)
            col_scales[:, :8] = 3.5
            w = w * row_scales * col_scales
        lin.weight.copy_(w.to(dtype=torch.bfloat16))
        if bias:
            b = torch.randn((vocab_size,), generator=gen, dtype=torch.float32) * 0.2
            lin.bias.copy_(b.to(dtype=torch.bfloat16))
    return lin


def _make_realistic_decode_queries(
    weight_bf16: torch.Tensor,
    num_queries: int,
    *,
    seed: int = 123,
    signal_strength: float = 1.8,
) -> torch.Tensor:
    """Build realistic LLM decode queries aligned with a few candidate vocab rows."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vocab_size, hidden_size = weight_bf16.shape
    w_f32 = weight_bf16.to(dtype=torch.float32)
    queries = []
    for _ in range(num_queries):
        top_ids = torch.randint(0, vocab_size, (3,), generator=gen)
        # Primary winning token + two competing runner-up tokens + isotropic background.
        x = (
            signal_strength * w_f32[top_ids[0]]
            + 0.45 * w_f32[top_ids[1]]
            + 0.25 * w_f32[top_ids[2]]
            + torch.randn((hidden_size,), generator=gen, dtype=torch.float32) * 0.015
        )
        queries.append(x)
    return torch.stack(queries, dim=0).to(dtype=torch.bfloat16)


def _dense_exact_logits(
    x_bf16: torch.Tensor,
    linear: nn.Linear,
    softcap: float = 0.0,
) -> torch.Tensor:
    logits = F.linear(
        x_bf16.to(dtype=torch.float32),
        linear.weight.to(dtype=torch.float32),
        linear.bias.to(dtype=torch.float32) if linear.bias is not None else None,
    )
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


def test_from_linear_no_weight_duplication_and_compact_index() -> None:
    vocab_size, hidden_size = 4096, 512
    lin = _make_bf16_linear(vocab_size, hidden_size, bias=True, seed=7)
    head = ScreenedBF16LMHead.from_linear(lin, group_size=64)

    assert head.weight is lin.weight
    assert head.weight.data_ptr() == lin.weight.data_ptr()
    assert head.bias is lin.bias
    assert head.q2_packed.dtype == torch.uint8
    assert head.q2_packed.shape == (vocab_size, hidden_size // 4)
    assert head.q2_packed.nbytes * 8 == lin.weight.nbytes  # 12.5% of BF16 bytes
    assert head.q2_scales.shape == (vocab_size, hidden_size // 64)
    assert head.res_l2_norms.dtype == torch.float32
    assert head.res_l2_norms.shape == (vocab_size,)
    assert torch.all(head.res_l2_norms >= 0.0)


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("use_bias", [False, True])
def test_exact_argmax_50_queries_and_pruning_rate(group_size: int, use_bias: bool) -> None:
    vocab_size, hidden_size = 4096, 512
    lin = _make_bf16_linear(vocab_size, hidden_size, bias=use_bias, seed=101, heavy_tailed=True)
    head = ScreenedBF16LMHead.from_linear(lin, group_size=group_size)
    queries = _make_realistic_decode_queries(lin.weight, num_queries=50, seed=202)

    survivor_fracs = []
    for i in range(50):
        x = queries[i : i + 1]
        ref_logits = _dense_exact_logits(x, lin)[0]
        ref_tok = int(torch.argmax(ref_logits).item())
        ref_val = float(ref_logits[ref_tok].item())

        tok, logit, surv = head.forward_argmax(x)
        assert int(tok.item()) == ref_tok
        assert torch.allclose(logit, torch.tensor([ref_val], dtype=torch.float32), atol=1e-4, rtol=1e-4)
        survivor_fracs.append(float(surv.item()) / vocab_size)

    mean_surv_frac = sum(survivor_fracs) / len(survivor_fracs)
    assert mean_surv_frac < 0.10, f"Expected <10% survivors, got {mean_surv_frac:.4f}"


@pytest.mark.parametrize("k", [1, 8, 32])
def test_exact_topk_values_and_indices(k: int) -> None:
    vocab_size, hidden_size = 4096, 512
    lin = _make_bf16_linear(vocab_size, hidden_size, bias=True, seed=303, heavy_tailed=True)
    head = ScreenedBF16LMHead.from_linear(lin, group_size=64)
    queries = _make_realistic_decode_queries(lin.weight, num_queries=15, seed=404)

    for i in range(15):
        x = queries[i : i + 1]
        ref_logits = _dense_exact_logits(x, lin)[0]
        ref_vals, ref_idxs = torch.topk(ref_logits, k, largest=True, sorted=True)

        vals, idxs, surv = head.forward_topk(x, k)
        assert vals.shape == (1, k)
        assert idxs.shape == (1, k)
        assert int(surv.item()) >= k
        assert torch.equal(idxs[0], ref_idxs), f"top-{k} index mismatch on query {i}"
        assert torch.allclose(vals[0], ref_vals, atol=1e-4, rtol=1e-4)


def test_cauchy_schwarz_zero_false_negatives_adversarial_and_uniform() -> None:
    """Verify lb <= exact <= ub for EVERY row and 0 false negatives on adversarial/uniform inputs."""
    vocab_size, hidden_size = 4096, 512
    gen = torch.Generator(device="cpu").manual_seed(555)

    # 1. Uniform distribution [-1, 1] (worst-case flat spectrum, no easy winner).
    lin_unif = nn.Linear(hidden_size, vocab_size, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        lin_unif.weight.copy_(
            (torch.rand((vocab_size, hidden_size), generator=gen) * 2.0 - 1.0).to(torch.bfloat16)
        )
    head_unif = ScreenedBF16LMHead.from_linear(lin_unif, group_size=64)

    x_unif = (torch.rand((8, hidden_size), generator=gen) * 2.0 - 1.0).to(torch.bfloat16)
    _approx, lb, ub = head_unif.compute_bounds(x_unif)
    exact = _dense_exact_logits(x_unif, lin_unif)
    assert torch.all(exact >= lb), "Cauchy-Schwarz lower bound violated on uniform distribution"
    assert torch.all(exact <= ub), "Cauchy-Schwarz upper bound violated on uniform distribution"

    tok, logit, _surv = head_unif.forward_argmax(x_unif)
    ref_tok = torch.argmax(exact, dim=-1)
    assert torch.equal(tok, ref_tok)
    assert torch.allclose(logit, exact[torch.arange(8), ref_tok], atol=1e-4, rtol=1e-4)

    # 2. Adversarial: craft x directly along a row's quantization residual to saturate Cauchy-Schwarz.
    w_f32 = lin_unif.weight.to(torch.float32)
    q2_packed, q2_scales, _ = build_screened_bf16_index(lin_unif.weight, group_size=64)
    from mate.cuda_ext._ops_gemv import _unpack_coarse_plane_i8_ref

    q2_i8 = _unpack_coarse_plane_i8_ref(q2_packed, hidden_size, 2).reshape(vocab_size, 8, 64)
    w_hat = (q2_i8.float() * q2_scales.float().unsqueeze(-1)).reshape(vocab_size, hidden_size)
    residual_row = (w_f32[17] - w_hat[17]).to(torch.bfloat16).unsqueeze(0)

    _a2, lb2, ub2 = head_unif.compute_bounds(residual_row)
    exact2 = _dense_exact_logits(residual_row, lin_unif)
    assert torch.all(exact2 >= lb2), "Cauchy-Schwarz LB violated on adversarial residual query"
    assert torch.all(exact2 <= ub2), "Cauchy-Schwarz UB violated on adversarial residual query"

    vals_k, idxs_k, _ = head_unif.forward_topk(residual_row, 8)
    ref_vals_k, ref_idxs_k = torch.topk(exact2[0], 8, largest=True, sorted=True)
    assert torch.equal(idxs_k[0], ref_idxs_k)
    assert torch.allclose(vals_k[0], ref_vals_k, atol=1e-4, rtol=1e-4)


def test_softcapping_prefill_fallback_and_preallocated_buffers() -> None:
    vocab_size, hidden_size = 1024, 256
    softcap = 30.0
    lin = _make_bf16_linear(vocab_size, hidden_size, bias=False, seed=808, heavy_tailed=True)
    head = ScreenedBF16LMHead.from_linear(lin, group_size=64, final_logit_softcapping=softcap)

    # Prefill M > 1 fallback via forward()
    x_prefill = _make_realistic_decode_queries(lin.weight, num_queries=4, seed=909)
    out_prefill = head(x_prefill)
    ref_prefill = _dense_exact_logits(x_prefill, lin, softcap=softcap).to(torch.bfloat16)
    assert out_prefill.shape == (4, vocab_size)
    assert torch.allclose(out_prefill.float(), ref_prefill.float(), atol=5e-2, rtol=1e-2)

    # Pre-allocated CUDA-graph-style output buffers on forward_argmax
    x_dec = x_prefill[:1]
    out_tok = torch.empty((1,), dtype=torch.int64)
    out_logit = torch.empty((1,), dtype=torch.float32)
    out_surv = torch.empty((1,), dtype=torch.int32)
    surv_buf = torch.empty((1, vocab_size), dtype=torch.int32)

    tok, logit, surv = head.forward_argmax(
        x_dec,
        out_tok=out_tok,
        out_logit=out_logit,
        survivor_count_out=out_surv,
        survivor_buf=surv_buf,
    )
    assert tok.data_ptr() == out_tok.data_ptr()
    assert logit.data_ptr() == out_logit.data_ptr()
    assert surv.data_ptr() == out_surv.data_ptr()

    ref_dec = _dense_exact_logits(x_dec, lin, softcap=softcap)[0]
    assert int(out_tok.item()) == int(torch.argmax(ref_dec).item())
    assert torch.allclose(out_logit, ref_dec.max().unsqueeze(0), atol=1e-4, rtol=1e-4)
