"""Unit and contract tests for GDN DeltaLog, L2 persistence, and adaptive speculative gating."""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mate.cli import build_parser
from mate.server import ForeSparkBatchScheduler, MateEngine, serve_model
from mate.speculative import (
    AdaptiveDraftGate,
    NativeMTPDrafter,
    SpeculativeConfig,
    SpeculativeEngineDriver,
    should_stop_adaptive_draft,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GDN_CU = REPO_ROOT / "mate" / "csrc" / "mate_gdn.cu"
GDN_CUH = REPO_ROOT / "mate" / "csrc" / "mate_gdn.cuh"


def _clamp_decay_log(g_raw: torch.Tensor) -> torch.Tensor:
    g_safe = torch.where(torch.isfinite(g_raw), g_raw, torch.full_like(g_raw, -20.0))
    return torch.clamp(g_safe, min=-20.0, max=0.0)


def _sanitize_finite(x: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isfinite(x), x, torch.zeros_like(x))


def _gdn_step_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    *,
    use_sigmoid_gate: bool = False,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference step-by-step GDN recurrence for [B, Hv, Dk, Dv] FP32 state."""
    dk = q.shape[-1]
    qn = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
    kn = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

    g_raw = -torch.exp(A_log) * F.softplus(a + dt_bias)
    g = _clamp_decay_log(g_raw)
    decay = torch.exp(g)
    beta = _sanitize_finite(torch.sigmoid(b))

    s_decayed = _sanitize_finite(state) * decay.unsqueeze(-1).unsqueeze(-1)
    kv_mem = torch.einsum("bhkv,bhk->bhv", s_decayed, kn)
    delta = _sanitize_finite((v - kv_mem) * beta.unsqueeze(-1))
    s_next = _sanitize_finite(s_decayed + torch.einsum("bhk,bhv->bhkv", kn, delta))
    out_raw = _sanitize_finite(torch.einsum("bhkv,bhk->bhv", s_next, qn))

    inv_rms = torch.rsqrt((out_raw * out_raw).mean(dim=-1, keepdim=True) + norm_eps)
    gate = torch.sigmoid(z) if use_sigmoid_gate else F.silu(z)
    out = _sanitize_finite(out_raw * inv_rms * norm_w * gate)
    return out, s_next


class _DeltaLogReference:
    """Python reference mirror of mate_gdn_deltalog_append_kernel + merge_kernel."""

    def __init__(self, state_base: torch.Tensor, max_steps: int = 8) -> None:
        self.state_base = state_base.clone()
        bs, hv, dk, dv = state_base.shape
        self.max_steps = int(max_steps)
        self.log_k = torch.zeros((bs, hv, self.max_steps, dk), dtype=torch.float32)
        self.log_delta = torch.zeros((bs, hv, self.max_steps, dv), dtype=torch.float32)
        self.log_g = torch.zeros((bs, hv, self.max_steps), dtype=torch.float32)
        self.cursor = 0

    def append(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        use_sigmoid_gate: bool = False,
        norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        dk = q.shape[-1]
        qn = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
        kn = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

        g_raw = -torch.exp(A_log) * F.softplus(a + dt_bias)
        g = _clamp_decay_log(g_raw)
        beta = _sanitize_finite(torch.sigmoid(b))

        cur_len = self.cursor
        w_decay: list[torch.Tensor] = [torch.empty(0)] * cur_len
        g_suffix = g.clone()
        for r in range(cur_len - 1, -1, -1):
            w_decay[r] = torch.exp(_clamp_decay_log(g_suffix))
            g_suffix = g_suffix + _clamp_decay_log(self.log_g[:, :, r])
        total_decay = torch.exp(_clamp_decay_log(g_suffix))

        # Single read-only pass over state_base.
        s0_k = torch.einsum("bhkv,bhk->bhv", self.state_base, kn)
        s0_q = torch.einsum("bhkv,bhk->bhv", self.state_base, qn)

        kv_mem = total_decay.unsqueeze(-1) * s0_k
        out_raw = total_decay.unsqueeze(-1) * s0_q
        for r in range(cur_len):
            kr = self.log_k[:, :, r, :]
            dr = self.log_delta[:, :, r, :]
            wr = w_decay[r].unsqueeze(-1)
            dot_kk = (kr * kn).sum(dim=-1, keepdim=True)
            dot_kq = (kr * qn).sum(dim=-1, keepdim=True)
            kv_mem = kv_mem + wr * dot_kk * dr
            out_raw = out_raw + wr * dot_kq * dr

        delta = _sanitize_finite((v - kv_mem) * beta.unsqueeze(-1))
        dot_kq_self = (kn * qn).sum(dim=-1, keepdim=True)
        out_raw = _sanitize_finite(out_raw + dot_kq_self * delta)

        self.log_k[:, :, cur_len, :] = kn
        self.log_delta[:, :, cur_len, :] = delta
        self.log_g[:, :, cur_len] = g
        self.cursor = cur_len + 1

        inv_rms = torch.rsqrt((out_raw * out_raw).mean(dim=-1, keepdim=True) + norm_eps)
        gate = torch.sigmoid(z) if use_sigmoid_gate else F.silu(z)
        return _sanitize_finite(out_raw * inv_rms * norm_w * gate)

    def merge(self) -> None:
        L = self.cursor
        if L <= 0:
            return
        bs, hv = self.log_g.shape[:2]
        w_decay: list[torch.Tensor] = [torch.empty(0)] * L
        g_suffix = torch.zeros((bs, hv), dtype=torch.float32)
        for r in range(L - 1, -1, -1):
            w_decay[r] = torch.exp(_clamp_decay_log(g_suffix))
            g_suffix = g_suffix + _clamp_decay_log(self.log_g[:, :, r])
        total_decay = torch.exp(_clamp_decay_log(g_suffix))

        acc = _sanitize_finite(self.state_base) * total_decay.unsqueeze(-1).unsqueeze(-1)
        for r in range(L):
            kr = self.log_k[:, :, r, :]
            dr = _sanitize_finite(self.log_delta[:, :, r, :]) * w_decay[r].unsqueeze(-1)
            acc = acc + torch.einsum("bhk,bhv->bhkv", kr, dr)
        self.state_base = _sanitize_finite(acc)
        self.cursor = 0


@pytest.mark.parametrize("use_sigmoid_gate", [False, True])
def test_deltalog_equivalence_both_gates(use_sigmoid_gate: bool) -> None:
    """DeltaLog M=8 append + batched rank-M merge matches step-by-step GDN within 1e-4."""
    torch.manual_seed(42 if not use_sigmoid_gate else 137)
    bs, hv, dk, dv = 2, 4, 32, 32
    merge_every = 8
    total_steps = 16

    s_init = torch.randn((bs, hv, dk, dv), dtype=torch.float32) * 0.25
    A_log = torch.randn((1, hv), dtype=torch.float32) * 0.3 - 1.0
    dt_bias = torch.randn((1, hv), dtype=torch.float32) * 0.2
    norm_w = torch.randn((1, 1, dv), dtype=torch.float32) * 0.2 + 1.0

    s_ref = s_init.clone()
    dlog = _DeltaLogReference(s_init, max_steps=merge_every)
    s0_snapshot = s_init.clone()

    max_out_diff = 0.0
    for step in range(total_steps):
        q = torch.randn((bs, hv, dk), dtype=torch.float32)
        k = torch.randn((bs, hv, dk), dtype=torch.float32)
        v = torch.randn((bs, hv, dv), dtype=torch.float32)
        z = torch.randn((bs, hv, dv), dtype=torch.float32)
        a = torch.randn((bs, hv), dtype=torch.float32) * 0.5
        b = torch.randn((bs, hv), dtype=torch.float32) * 0.5

        y_ref, s_ref = _gdn_step_reference(
            q, k, v, z, a, b, A_log, dt_bias, norm_w, s_ref,
            use_sigmoid_gate=use_sigmoid_gate,
        )
        y_dl = dlog.append(
            q, k, v, z, a, b, A_log, dt_bias, norm_w,
            use_sigmoid_gate=use_sigmoid_gate,
        )
        diff = float((y_ref - y_dl).abs().max().item())
        max_out_diff = max(max_out_diff, diff)

        if (step + 1) % merge_every != 0:
            # Base state S_0 must remain strictly untouched during append steps.
            assert torch.equal(dlog.state_base, s0_snapshot)
        else:
            dlog.merge()
            assert dlog.cursor == 0
            state_diff = float((s_ref - dlog.state_base).abs().max().item())
            assert state_diff < 1e-4, f"state drift {state_diff} exceeded 1e-4 at step {step}"
            s0_snapshot = dlog.state_base.clone()

    assert max_out_diff < 1e-4, f"output drift {max_out_diff} exceeded 1e-4"


def test_deltalog_silu_vs_sigmoid_gate_distinct() -> None:
    """Confirm silu(z) and sigmoid(z) gates produce genuinely distinct outputs."""
    torch.manual_seed(7)
    bs, hv, dk, dv = 1, 2, 16, 16
    s0 = torch.randn((bs, hv, dk, dv))
    q = torch.randn((bs, hv, dk))
    k = torch.randn((bs, hv, dk))
    v = torch.randn((bs, hv, dv))
    z = torch.full((bs, hv, dv), 2.0)
    a = torch.zeros((bs, hv))
    b = torch.zeros((bs, hv))
    A_log = torch.zeros((1, hv))
    dt_bias = torch.zeros((1, hv))
    norm_w = torch.ones((1, 1, dv))

    dl_silu = _DeltaLogReference(s0, max_steps=8)
    dl_sig = _DeltaLogReference(s0, max_steps=8)
    y_silu = dl_silu.append(q, k, v, z, a, b, A_log, dt_bias, norm_w, use_sigmoid_gate=False)
    y_sig = dl_sig.append(q, k, v, z, a, b, A_log, dt_bias, norm_w, use_sigmoid_gate=True)
    # At z=2.0, silu(2) = 2 * sigmoid(2), so outputs differ by factor ~2.
    assert float((y_silu - 2.0 * y_sig).abs().max().item()) < 1e-5
    assert float((y_silu - y_sig).abs().max().item()) > 1e-2


def test_deltalog_nan_inf_decay_clamping_safety() -> None:
    """Sticky-NaN guard clamps NaN/Inf decay and sanitizes merged state."""
    torch.manual_seed(99)
    bs, hv, dk, dv = 1, 2, 16, 16
    s0 = torch.randn((bs, hv, dk, dv)) * 0.5
    A_log = torch.tensor([[100.0, float("nan")]])
    dt_bias = torch.zeros((1, hv))
    norm_w = torch.ones((1, 1, dv))

    dlog = _DeltaLogReference(s0, max_steps=4)
    for _ in range(4):
        q = torch.randn((bs, hv, dk))
        k = torch.randn((bs, hv, dk))
        v = torch.randn((bs, hv, dv))
        z = torch.randn((bs, hv, dv))
        a = torch.tensor([[1e6, float("inf")]])
        b = torch.tensor([[0.5, float("nan")]])
        out = dlog.append(q, k, v, z, a, b, A_log, dt_bias, norm_w, use_sigmoid_gate=True)
        assert torch.isfinite(out).all()
    dlog.merge()
    assert torch.isfinite(dlog.state_base).all()
    assert dlog.cursor == 0


def test_mate_gdn_cuda_source_contract() -> None:
    """Verify DeltaLog kernels, SIGMOID_GATE template, L2 persistence, and isfinite guards."""
    cu_text = GDN_CU.read_text(encoding="utf-8")
    cuh_text = GDN_CUH.read_text(encoding="utf-8")

    for token in (
        "template <bool SIGMOID_GATE>",
        "mate_gdn_deltalog_append_kernel",
        "mate_gdn_deltalog_merge_kernel",
        "mate_cuda_gdn_deltalog_append",
        "mate_cuda_gdn_deltalog_merge",
        "mate_gdn_set_l2_persistence",
        "mate_gdn_reset_l2_persistence",
        "cudaAccessPropertyPersisting",
        "cudaDevAttrMaxPersistingL2CacheSize",
        "cudaStreamSetAttribute",
        "isfinite",
        "gdn_sigmoid",
    ):
        assert token in cu_text, f"missing {token!r} in mate_gdn.cu"

    for token in (
        "mate_cuda_gdn_deltalog_append",
        "mate_cuda_gdn_deltalog_merge",
        "mate_gdn_set_l2_persistence",
        "mate_gdn_reset_l2_persistence",
        "mate_cuda_gdn_set_l2_persistence",
        "mate_cuda_gdn_reset_l2_persistence",
    ):
        assert token in cuh_text, f"missing {token!r} in mate_gdn.cuh"


def test_adaptive_draft_gate_behavior() -> None:
    """AdaptiveDraftGate stops early on low confidence after min_tokens and disables at 0.0."""
    # Disabled when threshold <= 0.0.
    gate_off = AdaptiveDraftGate(threshold=0.0, min_tokens=1)
    assert not gate_off.enabled
    assert not gate_off.should_stop(top1_prob=0.01, drafted_count=3)
    assert gate_off.effective_length([0.05, 0.02, 0.01, 0.01], max_k=4) == 4

    # High confidence drafts full k.
    gate = AdaptiveDraftGate(threshold=0.6, min_tokens=2)
    assert gate.enabled
    assert gate.effective_length([0.92, 0.88, 0.75, 0.65, 0.61], max_k=5) == 5

    # Low confidence stops at batch_spec_min.
    assert not gate.should_stop(top1_prob=0.1, drafted_count=1)
    assert gate.should_stop(top1_prob=0.1, drafted_count=2)
    assert gate.effective_length([0.1, 0.1, 0.1, 0.1, 0.1], max_k=5) == 2

    # Confidence drop mid-way stops right after the low-confidence step.
    assert gate.effective_length([0.9, 0.85, 0.4, 0.95, 0.95], max_k=5) == 3

    # Direct helper agrees with class.
    assert not should_stop_adaptive_draft(0.2, drafted_count=1, threshold=0.5, min_tokens=2)
    assert should_stop_adaptive_draft(0.2, drafted_count=2, threshold=0.5, min_tokens=2)
    assert not should_stop_adaptive_draft(0.2, drafted_count=5, threshold=0.0, min_tokens=1)


class _DummyMTP(NativeMTPDrafter):
    """Minimal NativeMTPDrafter subclass that emits controlled logits per step."""

    def __init__(self, step_logits: list[torch.Tensor]) -> None:
        self.fr_spec_head = None
        self.valid_vocab_size = None
        self.lm_head = None
        self._step_logits = step_logits
        self.steps_run = 0

    def step_hidden(
        self,
        token_id: int,
        hidden: torch.Tensor,
        step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.steps_run += 1
        idx = min(step_idx, len(self._step_logits) - 1)
        marker = torch.full((1, 1, 1), float(idx), dtype=torch.float32)
        return hidden, marker

    def _project_full_logits(self, head_hidden: torch.Tensor) -> torch.Tensor:
        idx = int(head_hidden.reshape(-1)[0].item())
        return self._step_logits[idx]


def test_mtp_drafter_adaptive_early_stop_t1() -> None:
    """NativeMTPDrafter stops running MTP steps early when T=1 top-1 prob drops below threshold."""
    high_conf = torch.tensor([8.0, 0.0, 0.0, 0.0])  # softmax top-1 ~ 0.999
    low_conf = torch.tensor([0.1, 0.0, 0.0, 0.0])   # softmax top-1 ~ 0.27

    # High confidence: runs all k=5 steps.
    mtp_hi = _DummyMTP([high_conf] * 5)
    toks_hi, _ = mtp_hi.propose_with_dists(
        0,
        torch.zeros((1, 1, 4)),
        k=5,
        temperature=1.0,
        rng=torch.Generator().manual_seed(0),
        adaptive_gate=AdaptiveDraftGate(threshold=0.6, min_tokens=2),
    )
    assert len(toks_hi) == 5
    assert mtp_hi.steps_run == 5

    # Low confidence from step 0: stops at batch_spec_min=2 instead of running 5 steps.
    mtp_lo = _DummyMTP([low_conf] * 5)
    toks_lo, _ = mtp_lo.propose_with_dists(
        0,
        torch.zeros((1, 1, 4)),
        k=5,
        temperature=1.0,
        rng=torch.Generator().manual_seed(0),
        adaptive_gate=AdaptiveDraftGate(threshold=0.6, min_tokens=2),
    )
    assert len(toks_lo) == 2
    assert mtp_lo.steps_run == 2

    # Threshold 0.0 disables early stop even on low confidence.
    mtp_off = _DummyMTP([low_conf] * 5)
    toks_off, _ = mtp_off.propose_with_dists(
        0,
        torch.zeros((1, 1, 4)),
        k=5,
        temperature=1.0,
        rng=torch.Generator().manual_seed(0),
        adaptive_gate=AdaptiveDraftGate(threshold=0.0, min_tokens=2),
    )
    assert len(toks_off) == 5
    assert mtp_off.steps_run == 5


def test_cli_and_server_batch_spec_args() -> None:
    """CLI parser exposes --batch-spec-threshold / --batch-spec-min and server accepts them."""
    parser = build_parser()

    srv_default = parser.parse_args(["serve", "dummy/model"])
    assert srv_default.batch_spec_threshold == 0.0
    assert srv_default.batch_spec_min == 1

    srv_custom = parser.parse_args(
        ["serve", "dummy/model", "--batch-spec-threshold", "0.65", "--batch-spec-min", "2"]
    )
    assert srv_custom.batch_spec_threshold == pytest.approx(0.65)
    assert srv_custom.batch_spec_min == 2

    chat_custom = parser.parse_args(
        ["chat", "dummy/model", "--batch-spec-threshold", "0.45", "--batch-spec-min", "3"]
    )
    assert chat_custom.batch_spec_threshold == pytest.approx(0.45)
    assert chat_custom.batch_spec_min == 3

    # Verify SpeculativeConfig, SpeculativeEngineDriver, ForeSparkBatchScheduler, MateEngine, serve_model signatures.
    cfg = SpeculativeConfig(batch_spec_threshold=0.55, batch_spec_min=2)
    assert cfg.batch_spec_threshold == pytest.approx(0.55)
    assert cfg.batch_spec_min == 2

    for fn in (
        serve_model,
        MateEngine.__init__,
        ForeSparkBatchScheduler.__init__,
        SpeculativeEngineDriver.__init__,
    ):
        sig = inspect.signature(fn)
        assert "batch_spec_threshold" in sig.parameters
        assert "batch_spec_min" in sig.parameters
        assert sig.parameters["batch_spec_threshold"].default == 0.0
        assert sig.parameters["batch_spec_min"].default == 1

    sched = ForeSparkBatchScheduler(
        batch_spec_threshold=0.7,
        batch_spec_min=2,
        auto_start=False,
    )
    assert sched.adaptive_gate.enabled
    assert sched.adaptive_gate.threshold == pytest.approx(0.7)
    assert sched.adaptive_gate.min_tokens == 2
