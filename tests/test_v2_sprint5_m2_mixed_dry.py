"""Sprint 5 M2 tests: AlignQuant 2-band mixed precision, U34 OnQ/OPD, and DRY penalty."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.linear import BandedTrellisLinear, TrellisLinear
from mate.scale_tune import (
    OnPolicyDistillConfig,
    _jsd_sum_and_count,
    _kl_sum_and_count,
    _reverse_kl_sum_and_count,
    collect_on_policy_rollouts,
    run_on_policy_scale_recovery,
    tune_quantized_scales,
)
from mate.sensitivity import (
    LMHeadBandPlan,
    RowBlockBitPlan,
    build_probability_banded_lm_head_plan,
    build_row_block_bit_plan,
)
from mate.server import (
    ContinuousBatchScheduler,
    DRYPenaltyConfig,
    ForeSparkBatchScheduler,
    KVProvenance,
    MateEngine,
    ScheduledRequest,
    _ActiveSlot,
    _IncrementalDetokenizer,
    _apply_slot_logit_processors,
    apply_dry_repetition_penalty,
    resolve_dry_breaker_ids,
)


class _TinyQuantLM(nn.Module):
    """Minimal language model with BandedTrellisLinear / TrellisLinear for CPU tests."""

    def __init__(self, vocab_size: int = 32, hidden: int = 128, use_banded: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, hidden, bias=True)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self._use_banded = use_banded

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.embed(input_ids)
        h = self.norm(h)
        h = F.silu(self.proj(h))
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits)


class _DummyTokenizer:
    eos_token_id = 0

    def __init__(self) -> None:
        self._tok2id = {
            "\n": 10,
            ":": 11,
            '"': 12,
            "*": 13,
            "a": 1,
            "b": 2,
            "c": 3,
            "d": 4,
            "e": 5,
            "f": 6,
            "Wait": 7,
        }
        self._id2tok = {v: k for k, v in self._tok2id.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._tok2id:
            return [self._tok2id[text]]
        return [self._tok2id.get(ch, 1) for ch in text]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self._id2tok.get(int(i), "?") for i in ids)

    def __call__(self, prompt: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = self.encode(prompt, add_special_tokens=False) or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class _FixedFSM:
    """Minimal FSM allowing only a fixed subset of token IDs."""

    def __init__(self, allowed_ids: set[int]) -> None:
        self.allowed_ids = set(allowed_ids)
        self.advanced: list[int] = []

    def allowed_bitset(self, vocab_size: int) -> np.ndarray:
        n_words = (vocab_size + 31) // 32
        bits = np.zeros((n_words,), dtype=np.uint32)
        for tid in self.allowed_ids:
            if 0 <= tid < vocab_size:
                bits[tid >> 5] |= np.uint32(1 << (tid & 31))
        return bits

    def advance(self, tok_id: int) -> None:
        self.advanced.append(int(tok_id))


# ---------------------------------------------------------------------------
# 1. AlignQuant RowBlockBitPlan tests
# ---------------------------------------------------------------------------


def test_row_block_bit_plan_cta_alignment_budget_and_invertibility() -> None:
    torch.manual_seed(0)
    # 4 CTA blocks of 64 rows; make blocks 1 and 3 clearly highest sensitivity.
    scores = torch.ones(256, dtype=torch.float32)
    scores[64:128] = 10.0
    scores[192:256] = 20.0

    plan = build_row_block_bit_plan(
        scores, target_bpw=3.0, high_bits=4, low_bits=2, cta_block_rows=64
    )
    assert isinstance(plan, RowBlockBitPlan)
    assert plan.out_features == 256
    assert plan.cta_block_rows == 64
    assert plan.high_row_indices.numel() == 128
    assert plan.high_row_indices.numel() % 64 == 0
    assert plan.low_row_indices.numel() == 128
    assert math.isclose(plan.expected_bpw, 3.0, abs_tol=1e-9)

    # Top-2 blocks must be blocks 1 (64..127) and 3 (192..255).
    expected_high = torch.cat([torch.arange(64, 128), torch.arange(192, 256)])
    assert torch.equal(plan.high_row_indices, expected_high)

    # Permutation invertibility.
    ar = torch.arange(256, dtype=torch.long)
    assert torch.equal(plan.perm[plan.inv_perm], ar)
    assert torch.equal(plan.inv_perm[plan.perm], ar)

    # RMSNorm scale invariance: scaling scores by any positive constant yields identical plan.
    plan_scaled = build_row_block_bit_plan(
        scores * 13.7, target_bpw=3.0, high_bits=4, low_bits=2, cta_block_rows=64
    )
    assert torch.equal(plan_scaled.perm, plan.perm)
    assert torch.equal(plan_scaled.inv_perm, plan.inv_perm)
    assert plan_scaled.expected_bpw == plan.expected_bpw


def test_row_block_bit_plan_non_multiple_out_features_and_lm_head_guard() -> None:
    # 150 rows = 2 full 64-row CTA blocks + 22 tail rows.
    scores = torch.linspace(1.0, 150.0, 150)
    plan = build_row_block_bit_plan(
        scores, target_bpw=2.9, high_bits=4, low_bits=2, cta_block_rows=64
    )
    assert plan.high_row_indices.numel() == 64
    assert plan.high_row_indices.numel() % 64 == 0
    assert plan.low_row_indices.numel() == 86
    assert plan.expected_bpw <= 2.9 + 1e-9
    ar = torch.arange(150, dtype=torch.long)
    assert torch.equal(plan.perm[plan.inv_perm], ar)

    # Gen-1 Delta Guard #3: existing LMHeadBandPlan remains intact.
    probs = torch.softmax(torch.linspace(3.0, -3.0, 64), dim=0)
    lm_plan = build_probability_banded_lm_head_plan(probs, target_bpw=3.0, n_bands=8)
    assert isinstance(lm_plan, LMHeadBandPlan)
    assert int(lm_plan.row_bits.min().item()) >= 2


# ---------------------------------------------------------------------------
# 2. BandedTrellisLinear tests
# ---------------------------------------------------------------------------


def test_banded_trellis_linear_parity_shared_fwht_and_weight_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    linear = nn.Linear(128, 128, bias=True)
    scores = torch.ones(128)
    scores[64:128] = 5.0  # Second CTA block gets 4-bit, first gets 2-bit -> non-identity perm!
    plan = build_row_block_bit_plan(
        scores, target_bpw=3.0, high_bits=4, low_bits=2, cta_block_rows=64
    )
    assert not torch.equal(plan.inv_perm, torch.arange(128))

    banded = BandedTrellisLinear.from_linear(
        linear, plan, trellis_depth=8, seed=7
    )
    assert banded.high_band is not None
    assert banded.low_band is not None
    assert banded.high_band.bits == 4
    assert banded.low_band.bits == 2
    assert torch.equal(banded.high_band.signs_in, banded.low_band.signs_in)
    assert torch.equal(banded.signs_in, banded.high_band.signs_in)

    # Verify weight_bytes deduplicates shared signs_in.
    expected_bytes = (
        banded.high_band.weight_bytes()
        + banded.low_band.weight_bytes()
        - int(banded.signs_in.numel())
    )
    assert banded.weight_bytes() == expected_bytes

    # Verify higher-bit band has lower quantization MSE than lower-bit band.
    w_dq = banded.dequantize()
    assert w_dq.shape == linear.weight.shape
    mse_high = F.mse_loss(w_dq[64:128], linear.weight.data[64:128]).item()
    mse_low = F.mse_loss(w_dq[0:64], linear.weight.data[0:64]).item()
    assert mse_high < mse_low

    # Verify forward / dequantize parity AND single FWHT call in no_grad inference.
    fwht_calls = 0
    orig_rotate = banded._rotate_input

    def _counting_rotate(x_in: torch.Tensor) -> torch.Tensor:
        nonlocal fwht_calls
        fwht_calls += 1
        return orig_rotate(x_in)

    monkeypatch.setattr(banded, "_rotate_input", _counting_rotate)
    x = torch.randn(3, 4, 128)
    with torch.no_grad():
        y = banded(x)
    assert fwht_calls == 1
    y_ref = F.linear(x, w_dq, banded.bias)
    assert torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)


def test_banded_trellis_linear_scale_tune_integration() -> None:
    torch.manual_seed(11)
    ref_model = _TinyQuantLM(vocab_size=32, hidden=128)
    q_model = _TinyQuantLM(vocab_size=32, hidden=128)
    q_model.load_state_dict(ref_model.state_dict())

    scores = torch.ones(128)
    scores[64:128] = 4.0
    plan = build_row_block_bit_plan(
        scores, target_bpw=3.0, high_bits=4, low_bits=2, cta_block_rows=64
    )
    q_model.proj = BandedTrellisLinear.from_linear(
        q_model.proj, plan, trellis_depth=8, seed=3
    )

    batches = [{"input_ids": torch.randint(0, 32, (2, 8))} for _ in range(2)]
    report = tune_quantized_scales(
        q_model,
        batches,
        ref_model=ref_model,
        steps=10,
        lr=2e-2,
        tune_norms=False,
        tune_layer_scalars=False,
        top_k=None,
    )
    assert report.layers_tuned == 2  # high_band + low_band auto-discovered
    assert report.kl_end < report.kl_start
    assert isinstance(q_model.proj, BandedTrellisLinear)
    assert isinstance(q_model.proj.high_band, TrellisLinear)
    assert isinstance(q_model.proj.low_band, TrellisLinear)


# ---------------------------------------------------------------------------
# 3. U34 (OnQ / OPD On-Policy Reasoning Distillation) tests
# ---------------------------------------------------------------------------


def test_collect_on_policy_rollouts_strict_continuation_masking() -> None:
    torch.manual_seed(5)
    model = _TinyQuantLM(vocab_size=16, hidden=64)
    prompts = [{"input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)}]

    rollouts = collect_on_policy_rollouts(
        model, prompts, max_new_tokens=5, temperature=0.0
    )
    assert len(rollouts) == 1
    ids = rollouts[0]["input_ids"]
    mask = rollouts[0]["loss_mask"]
    assert ids.shape == (2, 9)
    assert mask.shape == (2, 9)
    # Prompt tokens strictly masked out (0.0), generated continuation tokens strictly 1.0.
    assert torch.all(mask[:, :4] == 0.0)
    assert torch.all(mask[:, 4:] == 1.0)
    assert torch.equal(ids[:, :4], prompts[0]["input_ids"])

    # EOS early-stop masking: force logits to emit eos_token_id=2 at step 0 for row 0.
    class _EosModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            bsz, seq = input_ids.shape
            logits = torch.full((bsz, seq, 8), -10.0)
            logits[0, :, 2] = 10.0  # row 0 always emits EOS=2
            logits[1, :, 3] = 10.0  # row 1 always emits token 3
            return SimpleNamespace(logits=logits)

    eos_rollouts = collect_on_policy_rollouts(
        _EosModel(),
        [{"input_ids": torch.tensor([[1, 1], [1, 1]], dtype=torch.long)}],
        max_new_tokens=4,
        temperature=0.0,
        eos_token_id=2,
        pad_token_id=0,
    )
    eos_ids = eos_rollouts[0]["input_ids"]
    eos_mask = eos_rollouts[0]["loss_mask"]
    assert eos_ids.shape == (2, 6)
    # Row 0: prompt [0,0], first generated EOS token active [1], subsequent pads masked [0,0,0].
    assert torch.equal(eos_mask[0], torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    assert torch.equal(eos_ids[0, 2:], torch.tensor([2, 0, 0, 0]))
    # Row 1: never hits EOS -> all 4 generated tokens active.
    assert torch.equal(eos_mask[1], torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]))


def test_reverse_kl_and_jsd_math_and_gradient_direction() -> None:
    # Bimodal teacher p_T vs unimodal student p_S: forward KL != reverse KL.
    p_t = torch.tensor([[[0.5, 0.5, 1e-6, 1e-6]]], dtype=torch.float32)
    p_t = p_t / p_t.sum(dim=-1, keepdim=True)
    log_p_t = torch.log(p_t)

    s_logits_fwd = torch.tensor([[[2.0, -1.0, 0.0, -2.0]]], requires_grad=True)
    s_logits_rev = s_logits_fwd.detach().clone().requires_grad_(True)
    s_logits_jsd = s_logits_fwd.detach().clone().requires_grad_(True)

    fwd_val, fwd_cnt = _kl_sum_and_count(s_logits_fwd, log_p_t, 1.0, None)
    rev_val, rev_cnt = _reverse_kl_sum_and_count(s_logits_rev, log_p_t, 1.0, None)
    jsd_val, jsd_cnt = _jsd_sum_and_count(s_logits_jsd, log_p_t, 1.0, None)

    assert fwd_cnt == rev_cnt == jsd_cnt == 1.0
    assert fwd_val.item() > 0.0
    assert rev_val.item() > 0.0
    assert 0.0 < jsd_val.item() <= math.log(2.0) + 1e-6
    assert not math.isclose(fwd_val.item(), rev_val.item(), rel_tol=1e-2)

    # Exact closed-form verification for reverse KL: sum q * (log q - log p_t).
    log_q = F.log_softmax(s_logits_rev.detach(), dim=-1)
    q = torch.exp(log_q)
    expected_rev = float((q * (log_q - log_p_t)).sum().item())
    assert math.isclose(rev_val.item(), expected_rev, abs_tol=1e-6)

    # Gradients are finite and differ in direction between forward and reverse KL.
    fwd_val.backward()
    rev_val.backward()
    jsd_val.backward()
    assert torch.isfinite(s_logits_fwd.grad).all()
    assert torch.isfinite(s_logits_rev.grad).all()
    assert torch.isfinite(s_logits_jsd.grad).all()
    assert not torch.allclose(s_logits_fwd.grad, s_logits_rev.grad)

    # Zero divergence at exact match.
    eq_rev, _ = _reverse_kl_sum_and_count(log_p_t, log_p_t, 1.0, None)
    eq_jsd, _ = _jsd_sum_and_count(log_p_t, log_p_t, 1.0, None)
    assert abs(eq_rev.item()) < 1e-6
    assert abs(eq_jsd.item()) < 1e-6

    # Top-k sparse teacher support (-inf entries) produces finite reverse KL & JSD.
    sparse_log_p = torch.tensor([[[math.log(0.7), math.log(0.3), float("-inf"), float("-inf")]]])
    sp_rev, _ = _reverse_kl_sum_and_count(s_logits_fwd.detach(), sparse_log_p, 1.0, None)
    sp_jsd, _ = _jsd_sum_and_count(s_logits_fwd.detach(), sparse_log_p, 1.0, None)
    assert torch.isfinite(sp_rev)
    assert torch.isfinite(sp_jsd)


def test_run_on_policy_scale_recovery_reduces_loss() -> None:
    torch.manual_seed(17)
    ref_model = _TinyQuantLM(vocab_size=24, hidden=64)
    q_model = _TinyQuantLM(vocab_size=24, hidden=64)
    q_model.load_state_dict(ref_model.state_dict())
    q_model.proj = TrellisLinear.from_linear(q_model.proj, bits=2, trellis_depth=8, seed=1)

    prompts = [{"input_ids": torch.randint(0, 24, (2, 4))} for _ in range(2)]
    cfg = OnPolicyDistillConfig(
        mode="opd",
        kl_direction="reverse",
        rollout_max_new_tokens=6,
        rollout_temperature=0.0,
    )
    report = run_on_policy_scale_recovery(
        q_model,
        ref_model,
        prompts,
        config=cfg,
        steps=10,
        lr=2e-2,
        tune_norms=False,
        tune_layer_scalars=False,
        top_k=None,
    )
    assert report.kl_end < report.kl_start
    assert report.kl_reduction_pct > 0.0

    # Verify default kl_direction='forward' on tune_quantized_scales is bit-identical to explicit.
    q_a = _TinyQuantLM(vocab_size=24, hidden=64)
    q_a.load_state_dict(ref_model.state_dict())
    q_a.proj = TrellisLinear.from_linear(q_a.proj, bits=2, trellis_depth=8, seed=2)
    q_b = _TinyQuantLM(vocab_size=24, hidden=64)
    q_b.load_state_dict(ref_model.state_dict())
    q_b.proj = TrellisLinear.from_linear(q_b.proj, bits=2, trellis_depth=8, seed=2)

    r_default = tune_quantized_scales(
        q_a, prompts, ref_model=ref_model, steps=4, lr=1e-2, tune_norms=False, top_k=None
    )
    r_explicit = tune_quantized_scales(
        q_b,
        prompts,
        ref_model=ref_model,
        steps=4,
        lr=1e-2,
        tune_norms=False,
        top_k=None,
        kl_direction="forward",
    )
    assert r_default.kl_end == r_explicit.kl_end
    assert torch.equal(q_a.proj.tile_scales, q_b.proj.tile_scales)


# ---------------------------------------------------------------------------
# 4. Opt-In DRY Continuation-Repetition Penalty tests
# ---------------------------------------------------------------------------


def test_dry_exact_penalty_formula_and_sequence_breakers() -> None:
    logits = torch.zeros(64, dtype=torch.float32)

    # Disabled by default: multiplier=0.0 is strict no-op returning identical tensor.
    default_cfg = DRYPenaltyConfig()
    assert default_cfg.multiplier == 0.0
    out_disabled = apply_dry_repetition_penalty(logits, [1, 2, 3, 4, 1, 2, 3], default_cfg)
    assert out_disabled is logits
    assert torch.equal(out_disabled, logits)

    # Match of length L=3 ending at [1, 2, 3] -> continuation token 4 penalized by
    # multiplier * base^(3 - 2) = 0.8 * 1.75^1 = 1.4.
    cfg = DRYPenaltyConfig(multiplier=0.8, base=1.75, allowed_length=2, penalty_last_n=64)
    history = [1, 2, 3, 4, 9, 1, 2, 3]
    out = apply_dry_repetition_penalty(logits, history, cfg)
    assert math.isclose(out[4].item(), -(0.8 * (1.75 ** 1)), abs_tol=1e-6)
    # All other tokens strictly untouched.
    mask = torch.ones(64, dtype=torch.bool)
    mask[4] = False
    assert torch.all(out[mask] == 0.0)

    # Multiple matches for same continuation token: maximal match length wins (L=4 vs L=2).
    history_multi = [5, 1, 2, 3, 4, 9, 2, 3, 4, 8, 5, 1, 2, 3]
    out_multi = apply_dry_repetition_penalty(logits, history_multi, cfg)
    assert math.isclose(out_multi[4].item(), -(0.8 * (1.75 ** (4 - 2))), abs_tol=1e-6)

    # Sequence breaker protection:
    tok = _DummyTokenizer()
    breakers = resolve_dry_breaker_ids(tok, cfg.sequence_breakers)
    assert {10, 11, 12, 13}.issubset(breakers)

    # Case A: breaker (10='\n') sits inside the suffix [1, 10, 3] -> match truncates to L=1 < 2 -> no penalty.
    out_brk_mid = apply_dry_repetition_penalty(
        logits, [1, 10, 3, 4, 9, 1, 10, 3], cfg, breaker_ids=breakers
    )
    assert torch.equal(out_brk_mid, logits)

    # Case B: continuation token itself is a breaker (10='\n') -> never penalized.
    out_brk_cont = apply_dry_repetition_penalty(
        logits, [1, 2, 3, 10, 9, 1, 2, 3], cfg, breaker_ids=breakers
    )
    assert torch.equal(out_brk_cont, logits)

    # Case C: last token is a breaker -> fast-path no-op.
    out_brk_tail = apply_dry_repetition_penalty(
        logits, [1, 2, 10, 4, 1, 2, 10], cfg, breaker_ids=breakers
    )
    assert torch.equal(out_brk_tail, logits)


def test_dry_fsm_ordering_and_scheduler_integration() -> None:
    tok = _DummyTokenizer()
    fsm = _FixedFSM(allowed_ids={4, 5})
    dry_cfg = DRYPenaltyConfig(multiplier=2.0, base=2.0, allowed_length=2)
    breakers = resolve_dry_breaker_ids(tok, dry_cfg.sequence_breakers)

    slot = _ActiveSlot(
        req_id="r1",
        handle=ScheduledRequest("r1"),
        prompt_ids=[1, 2, 3, 4, 1, 2, 3],
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        stop_seqs=[],
        provenance=KVProvenance(model_id="m"),
        session_id="s1",
        detok=_IncrementalDetokenizer(tok),
        eos_id=0,
        holdback=0,
        fsm=fsm,
        dry_config=dry_cfg,
        dry_breaker_ids=breakers,
        overthinking_logit_bias={7: -1.5},
    )

    # Raw logits prefer disallowed token 6 (score 10.0), then repeated token 4 (score 3.0),
    # then non-repeated allowed token 5 (score 2.0).
    raw_logits = torch.zeros(16, dtype=torch.float32)
    raw_logits[6] = 10.0
    raw_logits[4] = 3.0
    raw_logits[5] = 2.0

    # 1. _apply_slot_logit_processors: DRY penalizes token 4 by 2.0 * 2^(3-2) = 4.0 -> -1.0,
    #    FSM masks out token 6 to -inf -> token 5 wins!
    processed = _apply_slot_logit_processors(slot, raw_logits)
    assert processed[6].item() == float("-inf")
    assert math.isclose(processed[4].item(), -1.0, abs_tol=1e-6)
    assert math.isclose(processed[5].item(), 2.0, abs_tol=1e-6)

    sched = ContinuousBatchScheduler(tokenizer=tok, auto_start=False)
    assert sched._sample_for_slot(slot, raw_logits) == 5

    fs_sched = ForeSparkBatchScheduler(tokenizer=tok, auto_start=False)
    assert fs_sched._sample_with_fsm(slot, raw_logits) == 5

    # 2. When DRY is disabled (None), repeated token 4 wins (bit-identical to baseline).
    slot_no_dry = _ActiveSlot(
        req_id="r2",
        handle=ScheduledRequest("r2"),
        prompt_ids=[1, 2, 3, 4, 1, 2, 3],
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        stop_seqs=[],
        provenance=KVProvenance(model_id="m"),
        session_id="s2",
        detok=_IncrementalDetokenizer(tok),
        eos_id=0,
        holdback=0,
        fsm=fsm,
        dry_config=None,
    )
    assert sched._sample_for_slot(slot_no_dry, raw_logits) == 4

    # 3. Direct non-batched MateEngine.generate path respects DRY and is lossless when disabled.
    class _LoopingLM(nn.Module):
        def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
            bsz, seq = input_ids.shape
            logits = torch.zeros((bsz, seq, 16), dtype=torch.float32)
            # Always strongly prefer token 4 ('d'), second choice token 5 ('e').
            logits[:, :, 4] = 3.0
            logits[:, :, 5] = 2.0
            return SimpleNamespace(logits=logits)

    engine = MateEngine(
        model=_LoopingLM(),
        tokenizer=tok,
        model_name="tiny",
        use_isoquant_kv=False,
        enable_continuous_batching=False,
    )
    res_base = engine.generate("abcdabc", max_tokens=1, temperature=0.0)
    res_dry = engine.generate("abcdabc", max_tokens=1, temperature=0.0, dry_config=dry_cfg)
    assert res_base["text"] == "d"
    assert res_dry["text"] == "e"


def test_dry_long_repetition_no_overflow_or_nan() -> None:
    cfg = DRYPenaltyConfig(multiplier=0.8, base=1.75, allowed_length=2, penalty_last_n=2048)

    # Long repeating run within penalty_last_n=2048 must not raise OverflowError.
    out_1300 = apply_dry_repetition_penalty(torch.zeros(4, dtype=torch.float32), [1] * 1300, cfg)
    assert torch.isfinite(out_1300).all()
    assert math.isclose(out_1300[1].item(), -1e4, abs_tol=1e-3)
    assert out_1300[0].item() == 0.0 and out_1300[2].item() == 0.0 and out_1300[3].item() == 0.0

    # +inf logit on repeated token must stay +inf (never inf - inf = NaN).
    out_inf = apply_dry_repetition_penalty(
        torch.tensor([0.0, float("inf"), 1.0], dtype=torch.float32),
        [1] * 200,
        cfg,
    )
    assert not torch.isnan(out_inf).any()
    assert math.isinf(out_inf[1].item()) and out_inf[1].item() > 0.0
    assert out_inf[0].item() == 0.0 and out_inf[2].item() == 1.0

    # fp16 and bf16 finite logits remain finite under long repeating runs.
    for dtype in (torch.float16, torch.bfloat16):
        base_logits = torch.tensor([0.5, 2.0, -1.0, 0.0], dtype=dtype)
        out_lowp = apply_dry_repetition_penalty(base_logits, [1] * 1300, cfg)
        assert out_lowp.dtype == dtype
        assert torch.isfinite(out_lowp).all()
        assert float(out_lowp[1].item()) < -5000.0
        assert float(out_lowp[0].item()) == float(base_logits[0].item())

    # Multiplier >= max_penalty cap handles base > 1.0 without log domain errors.
    cfg_huge_mult = DRYPenaltyConfig(multiplier=2e4, base=1.75, allowed_length=2, penalty_last_n=64)
    out_huge = apply_dry_repetition_penalty(torch.zeros(4, dtype=torch.float32), [1] * 10, cfg_huge_mult)
    assert torch.isfinite(out_huge).all()
    assert math.isclose(out_huge[1].item(), -1e4, abs_tol=1e-3)


# ---------------------------------------------------------------------------
# 5. Repo hygiene check across all S5-M2 owned files
# ---------------------------------------------------------------------------


def test_s5_m2_repo_hygiene_ascii_and_forbidden_terms() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    owned = [
        repo_root / "mate" / "sensitivity.py",
        repo_root / "mate" / "linear.py",
        repo_root / "mate" / "scale_tune.py",
        repo_root / "mate" / "server.py",
        repo_root / "tests" / "test_v2_sprint5_m2_mixed_dry.py",
    ]
    forbidden = "pre" + "set"
    for path in owned:
        raw = path.read_bytes()
        non_ascii = [b for b in raw if b >= 128]
        assert not non_ascii, f"Non-ASCII bytes found in {path}: {non_ascii[:8]}"
        text = raw.decode("ascii")
        assert forbidden not in text.lower(), f"Forbidden term found in {path}"
