"""Tests for Inkling-2-Mini correctness fixes, fused input projection, prefill cache, and NaN/inf guards."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mate import hybrid_decode as hd_mod
from mate._sampling import (
    _logits_to_probs,
    _sample_from_probs,
    _sample_next_token,
    _sample_with_generator,
)
from mate.hybrid_decode import HybridFastDecodeRunner, _MoEBlockSpec, _extract_moe_spec
from mate.speculative import BilinearPathSelector


class _SimpleRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        y = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (y * self.weight.to(torch.float32)).to(x.dtype)


class _TinyInklingAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        d_rel: int = 8,
        rel_extent: int = 64,
        with_dyn_conv4: bool = True,
        with_gate: bool = True,
        with_q_rel: bool = True,
        sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = float(head_dim) ** -0.5
        self.is_inkling_attn = True
        self.no_rope = True
        self.sliding_window = sliding_window
        self.qk_l2_clip = 8.0
        self.rel_l2_clip = 4.0
        self.rel_extent = rel_extent
        self.d_rel_dim = d_rel
        self.use_v_norm = True
        self.v_norm_eps = 1e-6
        self.log_scale_n_floor = 16
        self.log_scale_alpha = 0.1

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.attn_gate_proj = (
            nn.Linear(hidden_size, num_heads * head_dim, bias=False) if with_gate else None
        )
        self.q_rel_proj = (
            nn.Linear(hidden_size, num_heads * d_rel, bias=False) if with_q_rel else None
        )
        self.rel_table = (
            nn.Parameter(torch.randn(rel_extent, d_rel) * 0.05) if with_q_rel else None
        )
        self.sink_logit = nn.Parameter(torch.zeros(num_heads))

        if with_dyn_conv4:
            self.dyn_conv4_k_proj = nn.Linear(hidden_size, num_kv_heads * 4, bias=False)
            self.dyn_conv4_v_proj = nn.Linear(hidden_size, num_kv_heads * 4, bias=False)
            self.dyn_conv4_k_bias = nn.Parameter(torch.randn(num_kv_heads, head_dim) * 0.02)
            self.dyn_conv4_v_bias = nn.Parameter(torch.randn(num_kv_heads, head_dim) * 0.02)
            self.dyn_conv4_residual = True
        else:
            self.dyn_conv4_k_proj = None
            self.dyn_conv4_v_proj = None


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()


class _TinyInklingLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        inter_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        with_dyn_conv4: bool = True,
        with_gate: bool = True,
        with_q_rel: bool = True,
        sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = _SimpleRMSNorm(hidden_size)
        self.post_attention_layernorm = _SimpleRMSNorm(hidden_size)
        self.self_attn = _TinyInklingAttention(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            with_dyn_conv4=with_dyn_conv4,
            with_gate=with_gate,
            with_q_rel=with_q_rel,
            sliding_window=sliding_window,
        )
        self.mlp = _TinySwiGLUMLP(hidden_size, inter_size)


class _TinyInklingModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 64,
        hidden_size: int = 32,
        inter_size: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
        num_kv_heads: int = 1,
        head_dim: int = 64,
        with_dyn_conv4: bool = True,
        with_gate: bool = True,
        with_q_rel: bool = True,
        sliding_windows: list[int | None] | None = None,
    ) -> None:
        super().__init__()
        sws = sliding_windows if sliding_windows is not None else [None] * num_layers
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=2048,
        )
        self.model = SimpleNamespace(
            embed_tokens=nn.Embedding(vocab_size, hidden_size),
            layers=nn.ModuleList(
                [
                    _TinyInklingLayer(
                        hidden_size,
                        inter_size,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        with_dyn_conv4=with_dyn_conv4,
                        with_gate=with_gate,
                        with_q_rel=with_q_rel,
                        sliding_window=sws[i],
                    )
                    for i in range(num_layers)
                ]
            ),
            norm=_SimpleRMSNorm(hidden_size),
        )
        self.embed_tokens = self.model.embed_tokens
        self.layers = self.model.layers
        self.norm = self.model.norm
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


def _make_tiny_inkling(seed: int = 7, **kwargs) -> _TinyInklingModel:
    torch.manual_seed(seed)
    model = _TinyInklingModel(**kwargs)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.mul_(0.25)
    return model


def test_dyn_conv4_rollback_matches_greedy_across_32_tokens() -> None:
    """Speculative verify_tokens + crop rollback must match pure greedy decode 100% across 32 tokens."""
    model = _make_tiny_inkling(seed=11, num_layers=2, head_dim=64, with_dyn_conv4=True)
    prompt = torch.tensor([[3, 17, 5, 42, 11, 29, 8, 19]], dtype=torch.long)

    # Reference pure greedy decode via M=1 decode_one.
    ref_runner = HybridFastDecodeRunner(
        copy.deepcopy(model),
        max_seq_len=128,
        kv_mode="fp16",
        use_cuda_graph=False,
        fuse_projections=False,
    )
    logits0 = ref_runner.prefill(prompt)
    ref_tokens = [int(torch.argmax(logits0[0]).item())]
    pos = int(prompt.shape[1])
    for _ in range(31):
        lg = ref_runner.decode_one(torch.tensor([[ref_tokens[-1]]]), pos)
        ref_tokens.append(int(torch.argmax(lg[0]).item()))
        pos += 1

    # Speculative verify + forced rejections + crop() rollback + graph-style start_pos=None M=1/multi steps.
    spec_runner = HybridFastDecodeRunner(
        copy.deepcopy(model),
        max_seq_len=128,
        kv_mode="fp16",
        use_cuda_graph=False,
        fuse_projections=True,
    )
    logits_s = spec_runner.prefill(prompt)
    got_tokens = [int(torch.argmax(logits_s[0]).item())]
    cur_pos = int(prompt.shape[1])

    step_idx = 0
    while len(got_tokens) < 32:
        anchor = got_tokens[-1]
        if step_idx % 3 == 0:
            # Verify via _decode_step_multi_body (start_pos=None path) with deliberately wrong tail drafts.
            drafts = [anchor, (anchor + 7) % 64, (anchor + 13) % 64, (anchor + 23) % 64]
            m = len(drafts)
            tok_2d = torch.tensor([drafts], dtype=torch.long)
            pos_v = torch.arange(cur_pos, cur_pos + m, dtype=torch.long)
            seq_v = torch.arange(cur_pos + 1, cur_pos + m + 1, dtype=torch.long)
            with torch.no_grad():
                v_logits = spec_runner._decode_step_multi_body(tok_2d, pos_v, seq_v)
            spec_runner._seq_len = cur_pos + m
            if spec_runner._uniform_kv is not None:
                spec_runner._uniform_kv.seq_len = cur_pos + m
            accepted = 0
            next_tok = int(torch.argmax(v_logits[0, 0]).item())
            while accepted + 1 < m and next_tok == drafts[accepted + 1]:
                accepted += 1
                next_tok = int(torch.argmax(v_logits[0, accepted]).item())
            # Roll back rejected drafts.
            spec_runner.crop(cur_pos + accepted + 1)
            for k_i in range(accepted):
                got_tokens.append(drafts[k_i + 1])
            got_tokens.append(next_tok)
            cur_pos += accepted + 1
        elif step_idx % 3 == 1:
            # Exercise graph-style M=1 body (start_pos_int=None) followed by a verified rejection + crop.
            tok_t = torch.tensor([[anchor]], dtype=torch.long)
            pos_t = torch.tensor([cur_pos], dtype=torch.long)
            seq_t = torch.tensor([cur_pos + 1], dtype=torch.long)
            with torch.no_grad():
                lg_m1, _ = spec_runner._decode_step_m1_body(
                    tok_t, pos_t, seq_t, start_pos_int=None
                )
            assert lg_m1 is not None
            spec_runner._seq_len = cur_pos + 1
            if spec_runner._uniform_kv is not None:
                spec_runner._uniform_kv.seq_len = cur_pos + 1
            nxt = int(torch.argmax(lg_m1[0]).item())
            got_tokens.append(nxt)
            cur_pos += 1
        else:
            # Standard verify_tokens with wrong drafts and rollback.
            wrong_d = [anchor, (anchor + 19) % 64, (anchor + 31) % 64]
            v_lg = spec_runner.verify_tokens(torch.tensor([wrong_d], dtype=torch.long), cur_pos)
            nxt = int(torch.argmax(v_lg[0, 0]).item())
            spec_runner.crop(cur_pos + 1)
            got_tokens.append(nxt)
            cur_pos += 1
        step_idx += 1

    got_tokens = got_tokens[:32]
    assert got_tokens == ref_tokens


def test_dyn_conv4_save_restore_mutable_states_preserves_hist() -> None:
    """_save_mutable_states and _restore_mutable_states must preserve dyn_conv4 k/v history buffers."""
    model = _make_tiny_inkling(seed=13, num_layers=1, head_dim=64, with_dyn_conv4=True)
    runner = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False
    )
    prompt = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    runner.prefill(prompt)

    saved = runner._save_mutable_states()
    k_hist_before = {k: v.clone() for k, v in runner._dyn_conv4_k_hist.items()}
    v_hist_before = {k: v.clone() for k, v in runner._dyn_conv4_v_hist.items()}
    assert k_hist_before and v_hist_before

    # Simulate warmup mutations via graph-style start_pos=None calls.
    tok_t = torch.tensor([[7]], dtype=torch.long)
    pos_t = torch.tensor([5], dtype=torch.long)
    seq_t = torch.tensor([6], dtype=torch.long)
    with torch.no_grad():
        runner._decode_step_m1_body(tok_t, pos_t, seq_t, start_pos_int=None)

    assert any(
        not torch.equal(runner._dyn_conv4_k_hist[k], k_hist_before[k]) for k in k_hist_before
    )

    runner._restore_mutable_states(saved)
    for k, orig in k_hist_before.items():
        assert torch.equal(runner._dyn_conv4_k_hist[k], orig)
    for k, orig in v_hist_before.items():
        assert torch.equal(runner._dyn_conv4_v_hist[k], orig)


@pytest.mark.parametrize("start_pos,m,cap", [(0, 1, 8), (7, 1, 8), (6, 4, 8), (5, 10, 8)])
def test_dyn_conv4_graph_safe_hist_update_matches_slice_update(
    start_pos: int, m: int, cap: int
) -> None:
    """_run_inkling_dyn_conv4 with start_pos=None must match start_pos=int across m=1, m>1, and wrap."""
    model = _make_tiny_inkling(seed=17, num_layers=1, head_dim=64, with_dyn_conv4=True)
    runner_a = HybridFastDecodeRunner(copy.deepcopy(model), max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    runner_b = HybridFastDecodeRunner(copy.deepcopy(model), max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    spec_a = runner_a._specs[0]
    spec_b = runner_b._specs[0]

    for r in (runner_a, runner_b):
        r._dyn_conv4_hist_cap = cap
        r._dyn_conv4_k_hist[(0, 0)] = torch.zeros(1, 1, cap, 64)
        r._dyn_conv4_k_pos[(0, 0)].fill_(start_pos)

    torch.manual_seed(99)
    h_src = torch.randn(1, m, 32)
    x_kv = torch.randn(1, 1, m, 64)

    out_a = runner_a._run_inkling_dyn_conv4(
        spec_a, 0, h_src, x_kv, is_v=False, start_pos=start_pos, update_cache=True
    )
    out_b = runner_b._run_inkling_dyn_conv4(
        spec_b, 0, h_src, x_kv, is_v=False, start_pos=None, update_cache=True
    )

    assert torch.equal(out_a, out_b)
    assert torch.equal(runner_a._dyn_conv4_k_hist[(0, 0)], runner_b._dyn_conv4_k_hist[(0, 0)])


def test_fused_inkling_in_proj_zero_extra_storage_and_parity() -> None:
    """Fused Inkling Q/gate/q_rel/K/V weight view uses zero extra storage and matches unfused outputs."""
    base_model = _make_tiny_inkling(
        seed=23, num_layers=2, head_dim=64, with_dyn_conv4=True, with_gate=True, with_q_rel=True
    )
    model_fused = copy.deepcopy(base_model)
    model_unfused = copy.deepcopy(base_model)

    runner_fused = HybridFastDecodeRunner(
        model_fused, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, fuse_projections=True
    )
    runner_unfused = HybridFastDecodeRunner(
        model_unfused, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, fuse_projections=False
    )

    for sp_f, sp_u in zip(runner_fused._specs, runner_unfused._specs):
        assert sp_f.inkling_fused_in_proj is not None
        assert sp_u.inkling_fused_in_proj is None
        fused_w, splits = sp_f.inkling_fused_in_proj
        base_ptr = fused_w.untyped_storage().data_ptr()
        # Every individual linear weight must be a view into fused_w (zero extra storage).
        for mod in (sp_f.q_proj, sp_f.attn_gate_proj, sp_f.q_rel_proj, sp_f.k_proj, sp_f.v_proj):
            assert mod is not None
            assert mod.weight.untyped_storage().data_ptr() == base_ptr
        assert sum(splits) == int(fused_w.shape[0])

        # Verify both pass-0 (y_q is None) and controller-pass (y_q is not None) parity.
        h = torch.randn(1, 5, 32)
        yq = torch.randn(1, 5, 32)
        yk = torch.randn(1, 5, 32)
        yv = torch.randn(1, 5, 32)

        qf, kf, vf, gf, rf, _ = runner_fused._run_inkling_in_proj(sp_f, h, None, None, None)
        qu, ku, vu, gu, ru, _ = runner_unfused._run_inkling_in_proj(sp_u, h, None, None, None)
        assert gu is None and ru is None
        assert gf is not None and rf is not None
        assert (qf - qu).abs().max().item() < 1e-5
        assert (kf - ku).abs().max().item() < 1e-5
        assert (vf - vu).abs().max().item() < 1e-5
        assert (gf - sp_u.attn_gate_proj(h)).abs().max().item() < 1e-5
        assert (rf - sp_u.q_rel_proj(h)).abs().max().item() < 1e-5

        qf2, kf2, vf2, gf2, rf2, _ = runner_fused._run_inkling_in_proj(sp_f, None, yq, yk, yv)
        qu2, ku2, vu2, _, _, hq_u = runner_unfused._run_inkling_in_proj(sp_u, None, yq, yk, yv)
        assert (qf2 - qu2).abs().max().item() < 1e-5
        assert (kf2 - ku2).abs().max().item() < 1e-5
        assert (vf2 - vu2).abs().max().item() < 1e-5
        assert gf2 is not None and (gf2 - sp_u.attn_gate_proj(hq_u)).abs().max().item() < 1e-5
        assert rf2 is not None and (rf2 - sp_u.q_rel_proj(hq_u)).abs().max().item() < 1e-5

    # End-to-end prefill + decode_one + verify_tokens parity.
    prompt = torch.tensor([[1, 9, 14, 22, 31, 4]], dtype=torch.long)
    lg_f = runner_fused.prefill(prompt)
    lg_u = runner_unfused.prefill(prompt)
    assert (lg_f - lg_u).abs().max().item() < 1e-5

    d_f = runner_fused.decode_one(torch.tensor([[12]]), 6)
    d_u = runner_unfused.decode_one(torch.tensor([[12]]), 6)
    assert (d_f - d_u).abs().max().item() < 1e-5

    v_f = runner_fused.verify_tokens(torch.tensor([[12, 15, 18]]), 7)
    v_u = runner_unfused.verify_tokens(torch.tensor([[12, 15, 18]]), 7)
    assert (v_f - v_u).abs().max().item() < 1e-5


def test_inkling_seq_len_hint_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """_decode_step_m1_body and _run_inkling_attend must forward seq_len_hint to r4kv_inkling_decode_attn."""
    model = _make_tiny_inkling(seed=29, num_layers=1, head_dim=64, with_dyn_conv4=False)
    runner = HybridFastDecodeRunner(
        model, max_seq_len=256, kv_mode="r4kv", use_cuda_graph=False
    )
    prompt = torch.tensor([[2, 4, 6, 8, 10]], dtype=torch.long)
    runner.prefill(prompt)

    recorded_hints: list[int] = []
    orig_fn = hd_mod.r4kv_inkling_decode_attn

    def _spy(*args, **kwargs):
        recorded_hints.append(int(kwargs.get("seq_len_hint", -999)))
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(hd_mod, "r4kv_inkling_decode_attn", _spy)

    # Explicit r4_seq_len_hint via _decode_step_m1_body (CUDA graph capture path).
    with torch.no_grad():
        runner._decode_step_m1_body(
            torch.tensor([[3]], dtype=torch.long),
            torch.tensor([5], dtype=torch.long),
            torch.tensor([6], dtype=torch.long),
            r4_seq_len_hint=511,
        )
    assert recorded_hints[-1] == 511

    # Derived from start_pos_int when r4_seq_len_hint is None.
    with torch.no_grad():
        runner._decode_step_m1_body(
            torch.tensor([[4]], dtype=torch.long),
            torch.tensor([6], dtype=torch.long),
            torch.tensor([7], dtype=torch.long),
            start_pos_int=6,
        )
    assert recorded_hints[-1] == 7

    # Multi-token verify_tokens (start_pos=7, m=4 -> seq_len_hint=11).
    recorded_hints.clear()
    runner.verify_tokens(torch.tensor([[5, 6, 7, 8]], dtype=torch.long), start_pos=7)
    assert len(recorded_hints) == 4
    assert all(h == 11 for h in recorded_hints)


def test_transient_global_prefill_kv_cache_parity_and_cleanup() -> None:
    """Transient global prefill KV cache matches unquantized prefill, stays close to R4KV, and clears in finally."""
    base_model = _make_tiny_inkling(
        seed=31, num_layers=1, hidden_size=16, inter_size=32, num_heads=2, num_kv_heads=1, head_dim=64,
        with_dyn_conv4=False,
    )
    seq_len = 1088
    prompt = torch.randint(0, 64, (1, seq_len), dtype=torch.long)

    runner_cached = HybridFastDecodeRunner(
        copy.deepcopy(base_model),
        max_seq_len=1200,
        kv_mode="r4kv",
        use_cuda_graph=False,
    )
    runner_uncached = HybridFastDecodeRunner(
        copy.deepcopy(base_model),
        max_seq_len=1200,
        kv_mode="r4kv",
        use_cuda_graph=False,
    )
    runner_uncached._prefill_global_kv_min_len = 10**9  # disable transient cache

    runner_fp32 = HybridFastDecodeRunner(
        copy.deepcopy(base_model),
        max_seq_len=1200,
        kv_mode="fp16",
        use_cuda_graph=False,
    )

    observed_during_prefill: list[int] = []
    orig_attend = runner_cached._run_inkling_attend

    def _spy_attend(*args, **kwargs):
        observed_during_prefill.append(len(runner_cached._prefill_global_kv_tmp))
        return orig_attend(*args, **kwargs)

    runner_cached._run_inkling_attend = _spy_attend  # type: ignore[method-assign]

    lg_cached = runner_cached.prefill(prompt, chunk_size=256)
    lg_uncached = runner_uncached.prefill(prompt, chunk_size=256)
    lg_fp32 = runner_fp32.prefill(prompt, chunk_size=256)

    # Transient cache must have been active during prefill and completely released afterwards.
    assert observed_during_prefill and all(c == 1 for c in observed_during_prefill)
    assert runner_cached._prefill_global_kv_tmp == {}

    # Exact match vs dense FP32 prefill and high cosine similarity vs R4KV-dequantized prefill.
    assert (lg_cached - lg_fp32).abs().max().item() < 1e-5
    cos = torch.nn.functional.cosine_similarity(lg_cached.float(), lg_uncached.float(), dim=-1).item()
    assert cos > 0.98

    # Subsequent R4KV decode must work cleanly using the R4KV cache populated during prefill.
    nxt_lg = runner_cached.decode_one(torch.tensor([[int(torch.argmax(lg_cached[0]).item())]]), seq_len)
    assert torch.isfinite(nxt_lg).all()

    # Verify finally: cleanup even if an exception occurs mid-prefill.
    def _boom(*args, **kwargs):
        assert len(runner_cached._prefill_global_kv_tmp) == 1
        raise RuntimeError("injected prefill failure")

    runner_cached._run_inkling_attend = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="injected prefill failure"):
        runner_cached.prefill(prompt, chunk_size=256)
    assert runner_cached._prefill_global_kv_tmp == {}


def test_native_nvfp4_and_mxfp8_moe_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """_extract_moe_spec and _run_moe_block must dispatch nvfp4_slabs and mxfp8_slabs via Path 2.5."""
    from mate.cuda_ext import _ops_moe

    calls: list[tuple[str, tuple[int, ...]]] = []

    def _fake_nvfp4(x, topk_ids, topk_weights, gu_w, gu_s, gu_s2, dn_w, dn_s, dn_s2, **kwargs):
        calls.append(("nvfp4", tuple(x.shape)))
        return x * 2.0

    def _fake_mxfp8(x, topk_ids, topk_weights, gu_w, gu_s, dn_w, dn_s, **kwargs):
        calls.append(("mxfp8", tuple(x.shape)))
        return x * 3.0

    monkeypatch.setattr(_ops_moe, "grouped_moe_nvfp4", _fake_nvfp4, raising=False)
    monkeypatch.setattr(_ops_moe, "grouped_moe_mxfp8", _fake_mxfp8, raising=False)

    class _FakeNativeMoE(nn.Module):
        def __init__(self, kind: str) -> None:
            super().__init__()
            self.router = nn.Linear(8, 4, bias=False)
            self.num_experts = 4
            self.top_k = 2
            dummy = torch.zeros(1)
            slabs = {
                "gate_up_packed": dummy,
                "gate_up_scales": dummy,
                "gate_up_scale2": dummy,
                "down_packed": dummy,
                "down_scales": dummy,
                "down_scale2": dummy,
            }
            if kind == "nvfp4":
                self.nvfp4_slabs = slabs
            else:
                self.mxfp8_slabs = slabs

    stub = object.__new__(HybridFastDecodeRunner)
    stub._collecting_moe_telemetry = False

    x = torch.randn(1, 3, 8)
    for kind, expected_scale in (("nvfp4", 2.0), ("mxfp8", 3.0)):
        layer = SimpleNamespace(mlp=_FakeNativeMoE(kind))
        spec = _extract_moe_spec(layer, 0, torch.device("cpu"))
        assert isinstance(spec, _MoEBlockSpec)
        out = stub._run_moe_block(spec, x)
        assert torch.allclose(out, x * expected_scale)
    assert calls == [("nvfp4", (3, 8)), ("mxfp8", (3, 8))]


def test_sampling_nan_inf_guards_and_finite_bit_exactness() -> None:
    """_logits_to_probs and _sample_from_probs must guard NaN/inf cleanly and stay bit-exact on finite inputs."""
    torch.manual_seed(41)
    finite_logits = torch.randn(128, dtype=torch.float32)

    # Bit-exact check on finite inputs (temperature > 0, top_p = 1.0).
    p_got = _logits_to_probs(finite_logits, temperature=0.8, top_p=1.0)
    p_ref = torch.softmax(finite_logits / 0.8, dim=-1)
    assert torch.equal(p_got, p_ref)

    # Bit-exact check with valid_vocab_size padding mask.
    p_masked = _logits_to_probs(finite_logits, temperature=0.8, top_p=1.0, valid_vocab_size=100)
    assert torch.all(p_masked[100:] == 0.0)
    assert torch.isfinite(p_masked).all()

    # NaN / +inf / -inf logits must produce finite normalized probabilities without RuntimeError.
    for bad in (
        torch.tensor([float("nan"), 1.0, -2.0, 0.5]),
        torch.tensor([float("inf"), 1.0, float("-inf"), float("nan")]),
        torch.tensor([float("-inf"), float("-inf"), float("-inf"), float("-inf")]),
        torch.tensor([float("nan"), float("nan"), float("nan"), float("nan")]),
    ):
        for temp in (0.0, 0.7, 1.0):
            for top_p in (1.0, 0.9):
                probs = _logits_to_probs(bad, temperature=temp, top_p=top_p)
                assert torch.isfinite(probs).all()
                assert (probs >= 0.0).all()
                assert abs(float(probs.sum().item()) - 1.0) < 1e-5
                tok = _sample_from_probs(probs, rng=torch.Generator().manual_seed(7))
                assert 0 <= tok < bad.numel()
                tok2 = _sample_next_token(bad, temperature=temp, top_p=top_p)
                assert 0 <= tok2 < bad.numel()
                tok3 = _sample_with_generator(
                    bad, temperature=temp, top_p=top_p, rng=torch.Generator().manual_seed(7)
                )
                assert 0 <= tok3 < bad.numel()

    # _sample_from_probs directly on broken probability vectors (NaN, negative, all-zero, inf).
    for bad_p in (
        torch.tensor([float("nan"), 0.5, 0.5]),
        torch.tensor([0.0, 0.0, 0.0]),
        torch.tensor([-1.0, -2.0, float("-inf")]),
        torch.tensor([float("inf"), float("nan"), 0.0]),
    ):
        tok = _sample_from_probs(bad_p, rng=torch.Generator().manual_seed(5))
        assert 0 <= tok < bad_p.numel()


def test_bilinear_markov_path_selector_fp16_overflow_and_nan_guard() -> None:
    """BilinearPathSelector must not overflow or emit NaN/inf in FP16 with large activations."""
    torch.manual_seed(53)
    selector = BilinearPathSelector(vocab_size=64, hidden_size=32, rank=8, top_k=6).to(torch.float16)
    with torch.no_grad():
        selector.proj_h.weight.fill_(10.0)

    # Hidden states that would overflow FP16 matmul (32 * 10 * 500 = 160000 > 65504).
    hs = torch.full((1, 4, 32), 500.0, dtype=torch.float16)
    logits = torch.randn(1, 4, 64, dtype=torch.float16)
    logits[0, 1, 0] = float("nan")
    logits[0, 2, 1] = float("inf")

    top_ids, top_unary, pair_scores = selector.score_transitions(logits, hs)
    assert torch.isfinite(top_unary).all()
    assert torch.isfinite(pair_scores).all()

    init_scores = selector._compute_init_scores(top_ids, top_unary, hs, anchor_id=5)
    assert torch.isfinite(init_scores).all()

    sampled_ids, step_q, _, chosen_q, confs = selector.sample_markov(
        logits, hs, anchor_id=5, temperature=1.0, top_p=0.95, rng=torch.Generator().manual_seed(3)
    )
    assert len(sampled_ids) == 4
    assert torch.isfinite(step_q).all()
    assert all(0.0 <= q <= 1.0 for q in chosen_q)
    assert all(0.0 <= c <= 1.0 for c in confs)


def test_decode_one_recaptures_r4_short_at_512() -> None:
    """decode_one must capture r4_short=True below 512 and recapture r4_short=False at pos+1 >= 512."""
    model = _make_tiny_inkling(seed=61, num_layers=1, head_dim=64, with_dyn_conv4=False)
    runner = HybridFastDecodeRunner(
        model, max_seq_len=1024, kv_mode="fp16", use_cuda_graph=False
    )
    runner.use_cuda_graph = True

    captures: list[bool | None] = []
    replays: list[tuple[int, int, int, bool]] = []

    class _FakeGraph:
        def replay(self) -> None:
            replays.append(
                (
                    int(runner._static_token_id.item()),
                    int(runner._static_pos.item()),
                    int(runner._static_seq_len.item()),
                    bool(runner._graph_r4_short),
                )
            )

    def _fake_capture(r4_short: bool | None = None) -> None:
        captures.append(r4_short)
        # Simulate real _capture_graph writing dummy values into static buffers before restore.
        runner._static_token_id.fill_(1)
        runner._static_pos.fill_(0)
        runner._static_seq_len.fill_(1)
        runner._graph = _FakeGraph()
        runner._graph_captured = True
        runner._graph_r4_short = bool(r4_short)
        runner._static_logits = torch.zeros((1, 64), dtype=torch.float32)

    runner._capture_graph = _fake_capture  # type: ignore[method-assign]

    # Short context (pos=127 -> seq_len=128 < 512): initial capture uses r4_short=True.
    runner.decode_one(torch.tensor([[9]], dtype=torch.long), pos=127)
    assert captures == [True]
    assert replays[-1] == (9, 127, 128, True)

    # Still short context (pos=510 -> seq_len=511 < 512): reuses captured graph without recapture.
    runner.decode_one(torch.tensor([[10]], dtype=torch.long), pos=510)
    assert captures == [True]
    assert replays[-1] == (10, 510, 511, True)

    # Long context boundary (pos=511 -> seq_len=512 >= 512): recaptures with r4_short=False
    # and still replays with the real token/pos (not clobbered by _capture_graph).
    runner.decode_one(torch.tensor([[11]], dtype=torch.long), pos=511)
    assert captures == [True, False]
    assert replays[-1] == (11, 511, 512, False)

    # Further long context (pos=600): stays on r4_short=False with no extra recapture.
    runner.decode_one(torch.tensor([[12]], dtype=torch.long), pos=600)
    assert captures == [True, False]
    assert replays[-1] == (12, 600, 601, False)


@pytest.mark.parametrize(
    "start_pos,m,cap,hist_dtype",
    [
        (0, 1, 8, torch.float32),
        (7, 1, 8, torch.bfloat16),
        (6, 4, 8, torch.float16),
        (5, 10, 8, torch.float32),
    ],
)
def test_inkling_dyn_conv4_fused_hist_matches_reference_update(
    start_pos: int, m: int, cap: int, hist_dtype: torch.dtype
) -> None:
    """inkling_dyn_conv4(..., hist=hist) must populate hist identically to manual ring writes."""
    from mate.cuda_ext._ops_kv import inkling_dyn_conv4

    torch.manual_seed(73)
    b_sz, h_kv, dim = 2, 2, 16
    x = torch.randn(b_sz, h_kv, m, dim, dtype=torch.float32)
    taps = torch.randn(b_sz, h_kv, m, 4, dtype=torch.float32)
    ring_a = torch.randn(b_sz, h_kv, 4, dim, dtype=torch.float32)
    ring_b = ring_a.clone()
    pos_a = torch.tensor([start_pos, start_pos + 3], dtype=torch.int64)
    pos_b = pos_a.clone()

    hist_init = torch.randn(b_sz, h_kv, cap, dim, dtype=hist_dtype)
    hist_got = hist_init.clone()
    hist_ref = hist_init.clone()
    for b_i in range(b_sz):
        p0 = int(pos_a[b_i].item())
        for t_i in range(m):
            hist_ref[b_i, :, (p0 + t_i) % cap, :] = x[b_i, :, t_i, :].to(dtype=hist_dtype)

    out_got = inkling_dyn_conv4(
        x, ring_a, taps, pos_a, update_ring=True, advance_ring_pos=True, hist=hist_got
    )
    out_ref = inkling_dyn_conv4(
        x, ring_b, taps, pos_b, update_ring=True, advance_ring_pos=True
    )

    assert torch.equal(out_got, out_ref)
    assert torch.equal(ring_a, ring_b)
    assert torch.equal(pos_a, pos_b)
    assert torch.equal(hist_got, hist_ref)

    # When update_ring=False, hist must remain untouched.
    hist_frozen = hist_init.clone()
    _ = inkling_dyn_conv4(
        x, ring_a.clone(), taps, pos_a.clone(), update_ring=False, advance_ring_pos=False, hist=hist_frozen
    )
    assert torch.equal(hist_frozen, hist_init)


def test_inkling_in_proj_batches_controller_layernorm_into_single_call() -> None:
    """Controller passes (y_q is not None) must invoke input_layernorm once for [y_q, y_k, y_v]."""
    model = _make_tiny_inkling(seed=83, num_layers=1, head_dim=64, with_dyn_conv4=False)
    runner = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, fuse_projections=True
    )
    spec = runner._specs[0]

    call_shapes: list[tuple[int, ...]] = []
    orig_norm = spec.input_layernorm

    class _CountingNorm(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            call_shapes.append(tuple(x.shape))
            return orig_norm(x)

    spec.input_layernorm = _CountingNorm()

    # Contiguous slice from y_ctrl [1, 1, 4, D] -> zero-copy [1, 3, D] fast path.
    torch.manual_seed(91)
    y_ctrl = torch.randn(1, 1, 4, 32)
    yq = y_ctrl[:, :, 0, :]
    yk = y_ctrl[:, :, 1, :]
    yv = y_ctrl[:, :, 2, :]

    q1, k1, v1, g1, r1, hq1 = runner._run_inkling_in_proj(spec, None, yq, yk, yv)
    assert call_shapes == [(1, 3, 32)]
    assert torch.allclose(hq1, orig_norm(yq), atol=1e-6, rtol=1e-6)
    assert torch.allclose(q1, spec.q_proj(orig_norm(yq)), atol=1e-5, rtol=1e-5)
    assert torch.allclose(k1, spec.k_proj(orig_norm(yk)), atol=1e-5, rtol=1e-5)
    assert v1 is not None and torch.allclose(v1, spec.v_proj(orig_norm(yv)), atol=1e-5, rtol=1e-5)
    assert g1 is not None and torch.allclose(g1, spec.attn_gate_proj(orig_norm(yq)), atol=1e-5, rtol=1e-5)
    assert r1 is not None and torch.allclose(r1, spec.q_rel_proj(orig_norm(yq)), atol=1e-5, rtol=1e-5)

    # Separate non-adjacent M=4 tensors -> torch.cat fallback, still a single layernorm call.
    call_shapes.clear()
    yq4 = torch.randn(1, 4, 32)
    yk4 = torch.randn(1, 4, 32)
    yv4 = torch.randn(1, 4, 32)
    q4, k4, v4, _, _, hq4 = runner._run_inkling_in_proj(spec, None, yq4, yk4, yv4)
    assert call_shapes == [(1, 12, 32)]
    assert torch.allclose(hq4, orig_norm(yq4), atol=1e-6, rtol=1e-6)
    assert torch.allclose(q4, spec.q_proj(orig_norm(yq4)), atol=1e-5, rtol=1e-5)
    assert torch.allclose(k4, spec.k_proj(orig_norm(yk4)), atol=1e-5, rtol=1e-5)
    assert v4 is not None and torch.allclose(v4, spec.v_proj(orig_norm(yv4)), atol=1e-5, rtol=1e-5)

