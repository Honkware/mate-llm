"""Tests for zero-host-sync CUDA-Graphed InklingMtpDrafter static path and crop_gpu."""
from __future__ import annotations

import ast
import inspect
import textwrap
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest
import torch
from safetensors.torch import save_file as safetensors_save_file

from mate.inkling_mtp import (
    InklingMtpAttention,
    InklingMtpDrafter,
    InklingMtpLayer,
    InklingMtpMarkovHead,
    InklingMtpSpeculatorAdapter,
    _NeoXRoPECache,
    _apply_lm_head_valid,
    _fp8_linear_fast,
    _sample_from_logits_gpu,
)


def _build_synthetic_mtp_state_dict(
    *,
    hidden_size: int = 64,
    num_layers: int = 3,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    intermediate_size: int = 128,
    padded_vocab_size: int = 96,
    markov_rank: int = 16,
    num_taps: int = 4,
    dtype: torch.dtype = torch.float32,
    seed: int = 1234,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def _rand(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype=dtype)

    def _norm(shape: tuple[int, ...]) -> torch.Tensor:
        return (1.0 + 0.05 * torch.randn(shape, generator=g, dtype=torch.float32)).to(dtype=dtype)

    q_out = num_heads * head_dim
    kv_out = num_kv_heads * head_dim
    rnn_in = 2 * markov_rank + 2 * hidden_size
    rnn_out = 3 * markov_rank

    sd: dict[str, torch.Tensor] = {
        "fuse_weight": _rand((num_layers + 1, num_taps), scale=0.3),
        "mask_embed": _rand((hidden_size,), scale=0.1),
        "norm.weight": _norm((hidden_size,)),
        "markov_head.dflare_norm.weight": _norm((hidden_size,)),
        "markov_head.markov_w1.weight": _rand((padded_vocab_size, markov_rank), scale=0.1),
        "markov_head.rnn_proj.weight": _rand((rnn_out, rnn_in), scale=0.06),
        "markov_head.rnn_proj.bias": _rand((rnn_out,), scale=0.05),
        "markov_head.hidden_out.weight": _rand((hidden_size, markov_rank), scale=0.06),
        "markov_head.hidden_out.bias": _rand((hidden_size,), scale=0.05),
    }

    for i in range(num_layers):
        p = f"layers.{i}"
        sd[f"{p}.dflare_norm.weight"] = _norm((hidden_size,))
        sd[f"{p}.input_layernorm.weight"] = _norm((hidden_size,))
        sd[f"{p}.post_attention_layernorm.weight"] = _norm((hidden_size,))
        sd[f"{p}.self_attn.q_proj.weight"] = _rand((q_out, hidden_size))
        sd[f"{p}.self_attn.k_proj.weight"] = _rand((kv_out, hidden_size))
        sd[f"{p}.self_attn.v_proj.weight"] = _rand((kv_out, hidden_size))
        sd[f"{p}.self_attn.k_proj_ctx.weight"] = _rand((kv_out, hidden_size))
        sd[f"{p}.self_attn.v_proj_ctx.weight"] = _rand((kv_out, hidden_size))
        sd[f"{p}.self_attn.q_norm.weight"] = _norm((head_dim,))
        sd[f"{p}.self_attn.k_norm.weight"] = _norm((head_dim,))
        sd[f"{p}.self_attn.k_norm_ctx.weight"] = _norm((head_dim,))
        sd[f"{p}.self_attn.o_proj.weight"] = _rand((hidden_size, q_out))
        sd[f"{p}.mlp.gate_proj.weight"] = _rand((intermediate_size, hidden_size))
        sd[f"{p}.mlp.up_proj.weight"] = _rand((intermediate_size, hidden_size))
        sd[f"{p}.mlp.down_proj.weight"] = _rand((hidden_size, intermediate_size))

    return sd


def _make_drafter_pair(
    tmp_path: Path,
    *,
    hidden_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    intermediate_size: int = 128,
    padded_vocab_size: int = 96,
    vocab_size: int = 92,
    markov_rank: int = 16,
    sliding_window_size: int = 6,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> tuple[InklingMtpDrafter, InklingMtpDrafter]:
    sd = _build_synthetic_mtp_state_dict(
        hidden_size=hidden_size,
        num_layers=3,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        padded_vocab_size=padded_vocab_size,
        markov_rank=markov_rank,
        dtype=dtype,
        seed=seed,
    )
    mtp_path = tmp_path / f"mtp_{seed}.safetensors"
    safetensors_save_file(sd, str(mtp_path))

    g = torch.Generator().manual_seed(seed + 100)
    embed_w = (torch.randn((padded_vocab_size, hidden_size), generator=g) * 0.2).to(dtype=dtype)
    lm_head_w = (torch.randn((padded_vocab_size, hidden_size), generator=g) * 0.2).to(dtype=dtype)

    kwargs = dict(
        embed_weight=embed_w,
        lm_head=lm_head_w,
        device="cpu",
        dtype=dtype,
        rms_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        vocab_size=vocab_size,
        sliding_window_size=sliding_window_size,
    )
    d_eager = InklingMtpDrafter.from_safetensors(mtp_path, **kwargs)
    d_fast = InklingMtpDrafter.from_safetensors(mtp_path, **kwargs)
    return d_eager, d_fast


@contextmanager
def _forbid_host_sync(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail immediately if any code invokes Tensor host-sync methods (.item/.cpu/.tolist/etc.)."""

    def _make_blocker(name: str):
        def _blocked(*args, **kwargs):
            raise AssertionError(f"Forbidden host sync call Tensor.{name}() in GPU fast path")

        return _blocked

    for attr in ("item", "tolist", "cpu", "numpy", "__int__", "__float__", "__bool__"):
        monkeypatch.setattr(torch.Tensor, attr, _make_blocker(attr), raising=True)
    yield


def test_zero_host_sync_ast_and_runtime_hot_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify zero .item()/.cpu()/.tolist() calls both statically (AST) and at runtime."""
    hot_fns = [
        _NeoXRoPECache.apply_static,
        InklingMtpAttention.project_context_kv_static,
        InklingMtpAttention.forward_static,
        InklingMtpLayer.forward_static,
        InklingMtpMarkovHead.step_static,
        InklingMtpMarkovHead.step_static_shortlist,
        _fp8_linear_fast,
        _apply_lm_head_valid,
        _sample_from_logits_gpu,
        InklingMtpDrafter.crop_gpu,
        InklingMtpDrafter.reset_gpu,
        InklingMtpDrafter.append_context_gpu,
        InklingMtpDrafter._embed_anchor_static,
        InklingMtpDrafter._execute_static_tap_ingest,
        InklingMtpDrafter._execute_static_backbone,
        InklingMtpDrafter._execute_static_markov_greedy,
        InklingMtpDrafter._execute_static_greedy,
        InklingMtpDrafter._execute_static_markov_stochastic,
        InklingMtpDrafter.draft_block_gpu,
    ]
    forbidden_attrs = {"item", "cpu", "tolist", "numpy", "synchronize"}
    for fn in hot_fns:
        src = inspect.getsource(fn)
        tree = ast.parse(textwrap.dedent(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(
                    f"Found forbidden host-sync attribute .{node.attr} in {fn.__qualname__}"
                )

    _, drafter = _make_drafter_pair(tmp_path, sliding_window_size=6, seed=11)
    drafter.capture_draft_graphs(batch_sizes=(1, 8), block_len=8, max_ctx_len=64)

    g = torch.Generator().manual_seed(22)
    h = drafter.config.hidden_size
    v = drafter.config.vocab_size

    taps_b1 = torch.randn((1, 8, 4, h), generator=g)
    step_tap_b1 = torch.randn((1, 1, 4, h), generator=g)
    anchor_b1 = torch.tensor([5], dtype=torch.int32)
    crop_b1 = torch.tensor([5], dtype=torch.int32)
    pos_b1 = torch.tensor([6], dtype=torch.int32)

    taps_b8 = torch.randn((8, 9, 4, h), generator=g)
    step_tap_b8 = torch.randn((8, 1, 4, h), generator=g)
    anchors_b8 = torch.randint(0, v, (8,), generator=g, dtype=torch.int32)
    crop_b8 = torch.tensor([4, 6, 5, 8, 3, 7, 5, 6], dtype=torch.int32)
    rng_t1 = torch.Generator().manual_seed(33)

    with _forbid_host_sync(monkeypatch):
        # B=1: append_context_gpu -> crop_gpu -> fused 1-tap draft_block_gpu -> replay greedy & T=1.0
        drafter.append_context_gpu(taps_b1)
        drafter.crop_gpu(crop_b1)
        ids_1, logits_1 = drafter.draft_block_gpu(
            anchor_b1, tapped_hiddens=step_tap_b1, temperature=0.0
        )
        assert tuple(ids_1.shape) == (1, 7)
        assert tuple(logits_1.shape) == (1, 7, v)

        ids_1p, logits_1p = drafter.draft_block_gpu(
            anchor_b1, pos_t=pos_b1, num_draft_tokens=4, temperature=0.0
        )
        assert tuple(ids_1p.shape) == (1, 4)
        assert tuple(logits_1p.shape) == (1, 4, v)

        ids_1s, logits_1s = drafter.draft_block_gpu(
            anchor_b1, temperature=1.0, top_p=0.9, rng=rng_t1
        )
        assert tuple(ids_1s.shape) == (1, 7)
        assert tuple(logits_1s.shape) == (1, 7, v)

        # B=8: reset_gpu -> append_context_gpu -> heterogeneous crop_gpu -> draft_block_gpu (greedy & T=1.0)
        drafter.reset_gpu()
        drafter.append_context_gpu(taps_b8)
        drafter.crop_gpu(crop_b8)
        ids_8, logits_8 = drafter.draft_block_gpu(
            anchors_b8, tapped_hiddens=step_tap_b8, temperature=0.0
        )
        assert tuple(ids_8.shape) == (8, 7)
        assert tuple(logits_8.shape) == (8, 7, v)

        ids_8s, probs_8s = drafter.draft_block_gpu(
            anchors_b8,
            num_draft_tokens=4,
            temperature=1.0,
            top_p=0.95,
            rng=rng_t1,
            return_probs=True,
        )
        assert tuple(ids_8s.shape) == (8, 4)
        assert tuple(probs_8s.shape) == (8, 4, v)


@pytest.mark.parametrize("batch_size", [1, 8])
def test_eager_vs_static_gpu_parity_greedy_and_t1(tmp_path: Path, batch_size: int) -> None:
    """Exact parity (< 1e-4 logits, exact token match) between draft_block and draft_block_gpu."""
    d_eager, d_fast = _make_drafter_pair(
        tmp_path, sliding_window_size=6, dtype=torch.float32, seed=100 + batch_size
    )
    d_fast.capture_draft_graph(batch_size=batch_size, block_len=8, max_ctx_len=64)

    g = torch.Generator().manual_seed(200 + batch_size)
    h = d_eager.config.hidden_size
    v = d_eager.config.vocab_size
    # Use ctx_len=11 > sliding_window_size=6 to exercise both local (0, 2) and global (1) masks.
    prefix = torch.randn((batch_size, 10, 4, h), generator=g)
    one_step = torch.randn((batch_size, 1, 4, h), generator=g)
    anchors = torch.randint(0, v, (batch_size,), generator=g, dtype=torch.long)

    # Eager: append prefix + one_step, then draft_block (T=0.0).
    d_eager.append_context(prefix)
    eager_ids_g, eager_logits_g = d_eager.draft_block(
        anchors, one_step, num_draft_tokens=7, temperature=0.0
    )

    # Static fast path: append prefix via append_context_gpu, then fused 1-tap draft_block_gpu.
    d_fast.append_context_gpu(prefix)
    fast_ids_g, fast_logits_g = d_fast.draft_block_gpu(
        anchors, one_step, num_draft_tokens=7, temperature=0.0
    )
    fast_ids_g = fast_ids_g.clone()
    fast_logits_g = fast_logits_g.clone()

    assert torch.equal(fast_ids_g, eager_ids_g)
    max_diff_g = float((fast_logits_g - eager_logits_g).abs().max().item())
    assert max_diff_g < 1e-4, f"B={batch_size} greedy logits max diff {max_diff_g} >= 1e-4"

    # Also verify K=4 slicing reuses captured block_len=8 state with exact parity.
    eager_ids_k4, eager_logits_k4 = d_eager.draft_block(
        anchors, None, num_draft_tokens=4, temperature=0.0
    )
    fast_ids_k4, fast_logits_k4 = d_fast.draft_block_gpu(
        anchors, None, num_draft_tokens=4, temperature=0.0
    )
    assert torch.equal(fast_ids_k4, eager_ids_k4)
    assert float((fast_logits_k4 - eager_logits_k4).abs().max().item()) < 1e-4

    # Stochastic T=1.0 (top_p=1.0 and top_p=0.9): exact token and logit parity with same RNG seed.
    for top_p in (1.0, 0.9):
        rng_e = torch.Generator().manual_seed(777)
        rng_f = torch.Generator().manual_seed(777)
        e_ids_t1, e_logits_t1 = d_eager.draft_block(
            anchors, None, num_draft_tokens=7, temperature=1.0, top_p=top_p, rng=rng_e
        )
        f_ids_t1, f_logits_t1 = d_fast.draft_block_gpu(
            anchors, None, num_draft_tokens=7, temperature=1.0, top_p=top_p, rng=rng_f
        )
        assert torch.equal(f_ids_t1, e_ids_t1)
        max_diff_t1 = float((f_logits_t1 - e_logits_t1).abs().max().item())
        assert max_diff_t1 < 1e-4, f"B={batch_size} T=1.0 top_p={top_p} max diff {max_diff_t1}"

        # Also check probability parity when return_probs=True.
        rng_ep = torch.Generator().manual_seed(888)
        rng_fp = torch.Generator().manual_seed(888)
        e_ids_p, e_probs = d_eager.draft_block(
            anchors,
            None,
            num_draft_tokens=5,
            temperature=1.0,
            top_p=top_p,
            rng=rng_ep,
            return_probs=True,
        )
        f_ids_p, f_probs = d_fast.draft_block_gpu(
            anchors,
            None,
            num_draft_tokens=5,
            temperature=1.0,
            top_p=top_p,
            rng=rng_fp,
            return_probs=True,
        )
        assert torch.equal(f_ids_p, e_ids_p)
        assert float((f_probs - e_probs).abs().max().item()) < 1e-4


def test_crop_gpu_rollback_parity_b1_and_heterogeneous_b8(tmp_path: Path) -> None:
    """Verify exact rollback parity with crop_gpu(seq_lens_tensor) after partial acceptance."""
    d_ref, d_fast = _make_drafter_pair(
        tmp_path, sliding_window_size=6, dtype=torch.float32, seed=404
    )
    d_fast.capture_draft_graphs(batch_sizes=(1, 8), block_len=8, max_ctx_len=64)

    g = torch.Generator().manual_seed(505)
    h = d_ref.config.hidden_size
    v = d_ref.config.vocab_size

    # --- B=1 rollback after partial acceptance ---
    prefix_1 = torch.randn((1, 6, 4, h), generator=g)
    verified_block_1 = torch.randn((1, 8, 4, h), generator=g)
    accepted_tail_1 = torch.randn((1, 3, 4, h), generator=g)
    anchor_1 = torch.tensor([13], dtype=torch.long)

    # Fast path: append prefix(6) + full verified block(8) -> total 14, then accept only 2 -> crop to 8.
    d_fast.append_context_gpu(prefix_1)
    d_fast.append_context_gpu(verified_block_1)
    d_fast.crop_gpu(torch.tensor([8], dtype=torch.int32))
    d_fast.append_context_gpu(accepted_tail_1)
    fast_ids_1, fast_logits_1 = d_fast.draft_block_gpu(anchor_1, num_draft_tokens=7, temperature=0.0)
    fast_ids_1 = fast_ids_1.clone()
    fast_logits_1 = fast_logits_1.clone()

    # Clean eager reference never saw rejected positions 8..13.
    d_ref.reset()
    clean_ctx_1 = torch.cat((prefix_1, verified_block_1[:, :2], accepted_tail_1), dim=1)
    d_ref.append_context(clean_ctx_1)
    ref_ids_1, ref_logits_1 = d_ref.draft_block(anchor_1, num_draft_tokens=7, temperature=0.0)

    assert torch.equal(fast_ids_1, ref_ids_1)
    assert float((fast_logits_1 - ref_logits_1).abs().max().item()) < 1e-4

    # --- B=8 heterogeneous partial acceptance rollback ---
    bsz = 8
    prefix_8 = torch.randn((bsz, 5, 4, h), generator=g)
    verified_8 = torch.randn((bsz, 8, 4, h), generator=g)
    next_step_8 = torch.randn((bsz, 2, 4, h), generator=g)
    anchors_8 = torch.randint(0, v, (bsz,), generator=g, dtype=torch.long)
    # Each batch row accepts a different count in [1..8] from verified_8!
    accepted_counts = [1, 4, 2, 7, 3, 8, 1, 5]
    kept_lens = torch.tensor([5 + c for c in accepted_counts], dtype=torch.int32)

    d_fast.reset()
    d_fast.append_context_gpu(prefix_8)
    d_fast.append_context_gpu(verified_8)
    d_fast.crop_gpu(kept_lens)
    d_fast.append_context_gpu(next_step_8)
    fast_ids_8, fast_logits_8 = d_fast.draft_block_gpu(anchors_8, num_draft_tokens=7, temperature=0.0)
    fast_ids_8 = fast_ids_8.clone()
    fast_logits_8 = fast_logits_8.clone()

    for b in range(bsz):
        c = accepted_counts[b]
        d_ref.reset()
        clean_b = torch.cat(
            (prefix_8[b : b + 1], verified_8[b : b + 1, :c], next_step_8[b : b + 1]),
            dim=1,
        )
        d_ref.append_context(clean_b)
        ref_ids_b, ref_logits_b = d_ref.draft_block(
            anchors_8[b : b + 1], num_draft_tokens=7, temperature=0.0
        )
        assert torch.equal(fast_ids_8[b : b + 1], ref_ids_b), f"Token mismatch at batch row {b}"
        diff_b = float((fast_logits_8[b : b + 1] - ref_logits_b).abs().max().item())
        assert diff_b < 1e-4, f"Logit mismatch at batch row {b}: {diff_b}"

    # Verify crop_gpu clamping semantics (never increases seq_len, clamps negative to 0).
    d_fast.crop_gpu(torch.tensor([999, 3, -5, 100, 4, 2, 0, 50], dtype=torch.int32))
    expected_after_clamp = [5 + 1 + 2, 3, 0, 5 + 7 + 2, 4, 2, 0, 5 + 5 + 2]
    assert d_fast.seq_lens_gpu is not None
    assert d_fast.seq_lens_gpu.tolist() == expected_after_clamp


def test_multi_batch_graph_pool_growth_reset_and_adapter_crop_gpu(tmp_path: Path) -> None:
    """Sequential capture_draft_graph(1..64) rebinds cleanly and reset() preserves graphs."""
    d_eager, d_fast = _make_drafter_pair(
        tmp_path,
        hidden_size=32,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
        padded_vocab_size=48,
        vocab_size=44,
        markov_rank=8,
        sliding_window_size=6,
        dtype=torch.float32,
        seed=606,
    )

    # Capture sequentially across all target batch sizes (1, 8, 32, 48, 64).
    for b in (1, 8, 32, 48, 64):
        st = d_fast.capture_draft_graph(batch_size=b, block_len=8, max_ctx_len=32)
        assert st.batch_size == b
        assert st.block_len == 8
        assert tuple(st.out_draft_ids.shape) == (b, 7)
        assert tuple(st.out_draft_logits.shape) == (b, 7, d_fast.config.vocab_size)

    assert len(d_fast._draft_graphs) == 5

    g = torch.Generator().manual_seed(707)
    h = d_fast.config.hidden_size
    v = d_fast.config.vocab_size

    # Run B=8, then reset(), then run B=1 -> both must preserve graph registry and exact parity.
    taps_8 = torch.randn((8, 6, 4, h), generator=g)
    anc_8 = torch.randint(0, v, (8,), generator=g)
    d_fast.append_context(taps_8)
    f8_ids, f8_logits = d_fast.draft_block_gpu(anc_8, num_draft_tokens=7, temperature=0.0)
    d_eager.append_context(taps_8)
    e8_ids, e8_logits = d_eager.draft_block(anc_8, num_draft_tokens=7, temperature=0.0)
    assert torch.equal(f8_ids, e8_ids)
    assert float((f8_logits - e8_logits).abs().max().item()) < 1e-4

    d_fast.reset()
    assert len(d_fast._draft_graphs) == 5

    taps_1 = torch.randn((1, 7, 4, h), generator=g)
    anc_1 = torch.tensor([3], dtype=torch.long)
    d_fast.append_context_gpu(taps_1)
    adapter = InklingMtpSpeculatorAdapter(d_fast, max_draft_tokens=7)
    adapter.crop_gpu(torch.tensor([5], dtype=torch.int32))
    assert d_fast.context_len == 5

    f1_ids, f1_logits = d_fast.draft_block_gpu(anc_1, num_draft_tokens=7, temperature=0.0)
    d_eager.reset()
    d_eager.append_context(taps_1[:, :5])
    e1_ids, e1_logits = d_eager.draft_block(anc_1, num_draft_tokens=7, temperature=0.0)
    assert torch.equal(f1_ids, e1_ids)
    assert float((f1_logits - e1_logits).abs().max().item()) < 1e-4


def test_cuda_graph_replay_dispatch_and_bf16_parity(tmp_path: Path) -> None:
    """Verify CUDA Graph replay hooks fire cleanly for greedy/tap/T=1.0 and BF16+INT4 works."""
    d_eager, d_fast = _make_drafter_pair(
        tmp_path, sliding_window_size=6, dtype=torch.bfloat16, seed=808
    )
    st = d_fast.capture_draft_graph(batch_size=1, block_len=8, max_ctx_len=32)

    g = torch.Generator().manual_seed(909)
    h = d_fast.config.hidden_size
    prefix = torch.randn((1, 8, 4, h), generator=g).to(torch.bfloat16)
    step_tap = torch.randn((1, 1, 4, h), generator=g).to(torch.bfloat16)
    anchor = torch.tensor([7], dtype=torch.long)

    # Wire lightweight replay shims that execute the exact static functions and count replays.
    counts = {"greedy": 0, "greedy_tap": 0, "backbone": 0, "backbone_tap": 0}

    class _FakeGraph:
        def __init__(self, key: str, fn) -> None:
            self._key = key
            self._fn = fn

        def replay(self) -> None:
            counts[self._key] += 1
            self._fn()

    st.graph_greedy = _FakeGraph("greedy", lambda: d_fast._execute_static_greedy(st, with_tap_ingest=False))
    st.graph_greedy_with_tap = _FakeGraph(
        "greedy_tap", lambda: d_fast._execute_static_greedy(st, with_tap_ingest=True)
    )
    st.graph_backbone = _FakeGraph(
        "backbone", lambda: d_fast._execute_static_backbone(st, with_tap_ingest=False)
    )
    st.graph_backbone_with_tap = _FakeGraph(
        "backbone_tap", lambda: d_fast._execute_static_backbone(st, with_tap_ingest=True)
    )

    d_fast.append_context_gpu(prefix)
    # 1) Greedy without tap -> replays graph_greedy.
    f_ids_1, f_lg_1 = d_fast.draft_block_gpu(anchor, None, num_draft_tokens=7, temperature=0.0)
    f_ids_1, f_lg_1 = f_ids_1.clone(), f_lg_1.clone()
    assert counts["greedy"] == 1

    # 2) Greedy with K=4 -> reuses captured block_len=8 graph_greedy!
    f_ids_k4, _ = d_fast.draft_block_gpu(anchor, None, num_draft_tokens=4, temperature=0.0)
    assert counts["greedy"] == 2
    assert torch.equal(f_ids_k4, f_ids_1[:, :4])

    # 3) Greedy with 1-token tap -> replays graph_greedy_with_tap.
    f_ids_2, f_lg_2 = d_fast.draft_block_gpu(anchor, step_tap, num_draft_tokens=7, temperature=0.0)
    f_ids_2, f_lg_2 = f_ids_2.clone(), f_lg_2.clone()
    assert counts["greedy_tap"] == 1

    # 4) Stochastic T=1.0 without tap -> replays graph_backbone.
    rng_f = torch.Generator().manual_seed(123)
    rng_e = torch.Generator().manual_seed(123)
    f_ids_t1, f_lg_t1 = d_fast.draft_block_gpu(
        anchor, None, num_draft_tokens=7, temperature=1.0, top_p=1.0, rng=rng_f
    )
    assert counts["backbone"] == 1

    # Compare against eager BF16 drafter.
    d_eager.append_context(prefix)
    e_ids_1, e_lg_1 = d_eager.draft_block(anchor, None, num_draft_tokens=7, temperature=0.0)
    assert torch.equal(f_ids_1, e_ids_1)
    assert float((f_lg_1.float() - e_lg_1.float()).abs().max().item()) < 5e-2

    e_ids_2, e_lg_2 = d_eager.draft_block(anchor, step_tap, num_draft_tokens=7, temperature=0.0)
    assert torch.equal(f_ids_2, e_ids_2)
    assert float((f_lg_2.float() - e_lg_2.float()).abs().max().item()) < 5e-2

    e_ids_t1, e_lg_t1 = d_eager.draft_block(
        anchor, None, num_draft_tokens=7, temperature=1.0, top_p=1.0, rng=rng_e
    )
    assert torch.equal(f_ids_t1, e_ids_t1)
    assert float((f_lg_t1.float() - e_lg_t1.float()).abs().max().item()) < 5e-2

    # 5) 4-bit quantized backbone works cleanly through static draft_block_gpu.
    d_fast.quantize_backbone_4bit_()
    d_eager.quantize_backbone_4bit_()
    st.graph_greedy = None
    fq_ids, fq_lg = d_fast.draft_block_gpu(anchor, None, num_draft_tokens=7, temperature=0.0)
    eq_ids, eq_lg = d_eager.draft_block(anchor, None, num_draft_tokens=7, temperature=0.0)
    assert torch.isfinite(fq_lg).all()
    assert torch.equal(fq_ids, eq_ids)
    assert float((fq_lg.float() - eq_lg.float()).abs().max().item()) < 5e-2


def test_sample_from_logits_gpu_nan_and_inf_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """_sample_from_logits_gpu handles all-NaN, +inf, and -inf rows cleanly at T=1.0 without host sync."""
    vocab = 32
    logits = torch.zeros((6, vocab), dtype=torch.bfloat16)
    logits[0].fill_(float("nan"))
    logits[1].fill_(float("-inf"))
    logits[2].fill_(float("inf"))
    logits[3, 5] = float("inf")
    logits[3, 7] = float("nan")
    logits[4, :] = torch.linspace(-4.0, 4.0, vocab, dtype=torch.bfloat16)
    logits[5, 0] = float("nan")
    logits[5, 1] = float("-inf")
    logits[5, 2] = float("inf")

    for top_p in (1.0, 0.9):
        rng = torch.Generator().manual_seed(91)
        with monkeypatch.context() as mp:
            with _forbid_host_sync(mp):
                toks, probs = _sample_from_logits_gpu(logits, temperature=1.0, top_p=top_p, rng=rng)
        assert tuple(toks.shape) == (6,)
        assert tuple(probs.shape) == (6, vocab)
        assert torch.isfinite(probs).all()
        assert bool((probs >= 0.0).all().item())
        assert torch.allclose(probs.sum(dim=-1), torch.ones(6, dtype=probs.dtype), atol=1e-5)
        assert bool(((toks >= 0) & (toks < vocab)).all().item())


def test_greedy_skip_logits_matches_eager_tokens(tmp_path: Path) -> None:
    """Greedy drafting with return_logits=False matches eager greedy tokens without softcap work."""
    d_eager, d_fast = _make_drafter_pair(
        tmp_path, sliding_window_size=6, dtype=torch.bfloat16, seed=919
    )
    d_fast.capture_draft_graph(
        batch_size=4,
        block_len=8,
        max_ctx_len=32,
        greedy_materialize_logits=False,
    )
    g = torch.Generator().manual_seed(920)
    h = d_eager.config.hidden_size
    v = d_eager.config.vocab_size
    prefix = torch.randn((4, 8, 4, h), generator=g).to(torch.bfloat16)
    anchors = torch.randint(0, v, (4,), generator=g, dtype=torch.long)

    d_eager.append_context(prefix)
    eager_ids, _ = d_eager.draft_block(anchors, None, num_draft_tokens=7, temperature=0.0)

    d_fast.append_context_gpu(prefix)
    fast_ids, _ = d_fast.draft_block_gpu(
        anchors, None, num_draft_tokens=7, temperature=0.0, return_logits=False
    )
    assert torch.equal(fast_ids, eager_ids)


def test_markov_shortlist_agreement_and_zero_host_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markov top-S shortlist agrees >= 99% with full-vocab greedy drafting and has zero host sync."""
    vocab_size = 512
    padded_vocab_size = 544
    hidden_size = 64
    sd = _build_synthetic_mtp_state_dict(
        hidden_size=hidden_size,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        padded_vocab_size=padded_vocab_size,
        markov_rank=16,
        dtype=torch.float32,
        seed=1337,
    )
    # Match real DSpark scale where base lm_head dominates and Markov head provides a residual delta.
    sd["markov_head.hidden_out.weight"] = sd["markov_head.hidden_out.weight"] * 0.2
    sd["markov_head.hidden_out.bias"] = sd["markov_head.hidden_out.bias"] * 0.2
    mtp_path = tmp_path / "mtp_shortlist.safetensors"
    safetensors_save_file(sd, str(mtp_path))

    g = torch.Generator().manual_seed(1440)
    embed_w = torch.randn((padded_vocab_size, hidden_size), generator=g) * 0.3
    lm_head_w = torch.randn((padded_vocab_size, hidden_size), generator=g) * 0.6

    d_full = InklingMtpDrafter.from_safetensors(
        mtp_path,
        embed_weight=embed_w,
        lm_head=lm_head_w,
        device="cpu",
        dtype=torch.float32,
        vocab_size=vocab_size,
        sliding_window_size=6,
        markov_shortlist_k=-1,
    )
    d_short = InklingMtpDrafter.from_safetensors(
        mtp_path,
        embed_weight=embed_w,
        lm_head=lm_head_w,
        device="cpu",
        dtype=torch.float32,
        vocab_size=vocab_size,
        sliding_window_size=6,
        markov_shortlist_k=64,
    )

    assert d_full._resolve_markov_shortlist_k(1, write_logits=False) == 0
    assert d_short._resolve_markov_shortlist_k(1, write_logits=False) == 64
    assert d_short._resolve_markov_shortlist_k(1, write_logits=True) == 0

    for bsz in (1, 4):
        d_full.capture_draft_graph(
            batch_size=bsz,
            block_len=8,
            max_ctx_len=32,
            greedy_materialize_logits=False,
        )
        st_short = d_short.capture_draft_graph(
            batch_size=bsz,
            block_len=8,
            max_ctx_len=32,
            greedy_materialize_logits=False,
        )
        assert st_short.markov_shortlist_k == 64

    shortlist_calls = 0
    orig_step = d_short.markov_head.step_static_shortlist

    def _spy_step(*args, **kwargs):
        nonlocal shortlist_calls
        shortlist_calls += 1
        return orig_step(*args, **kwargs)

    monkeypatch.setattr(d_short.markov_head, "step_static_shortlist", _spy_step)

    total_tokens = 0
    matched_tokens = 0
    for trial in range(25):
        bsz = 1 if (trial % 2 == 0) else 4
        prefix = torch.randn((bsz, 6, 4, hidden_size), generator=g)
        anchors = torch.randint(0, vocab_size, (bsz,), generator=g, dtype=torch.long)

        d_full.reset()
        d_short.reset()
        d_full.append_context_gpu(prefix)
        d_short.append_context_gpu(prefix)

        full_ids, _ = d_full.draft_block_gpu(
            anchors, None, num_draft_tokens=7, temperature=0.0, return_logits=False
        )
        full_ids = full_ids.clone()

        with monkeypatch.context() as mp:
            with _forbid_host_sync(mp):
                short_ids, _ = d_short.draft_block_gpu(
                    anchors, None, num_draft_tokens=7, temperature=0.0, return_logits=False
                )
        short_ids = short_ids.clone()
        total_tokens += int(full_ids.numel())
        matched_tokens += int((short_ids == full_ids).sum().item())

    agreement = matched_tokens / float(total_tokens)
    assert shortlist_calls == 25 * 7
    assert agreement >= 0.99, f"Expected shortlist agreement >= 0.99, got {agreement:.4f}"

    # Requesting exact logits (return_logits=True) must bypass shortlist and match full logits.
    before_calls = shortlist_calls
    exact_ids, exact_logits = d_short.draft_block_gpu(
        anchors, None, num_draft_tokens=7, temperature=0.0, return_logits=True
    )
    ref_ids, ref_logits = d_full.draft_block_gpu(
        anchors, None, num_draft_tokens=7, temperature=0.0, return_logits=True
    )
    assert shortlist_calls == before_calls
    assert torch.equal(exact_ids, ref_ids)
    assert float((exact_logits - ref_logits).abs().max().item()) < 1e-4


def test_gumbel_max_exact_distribution_and_zero_nan_stability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gumbel-max sampling at top_p=1.0 matches exact softmax distribution and handles NaN/Inf cleanly."""
    base_logits = torch.tensor(
        [2.4, 1.8, 1.2, 0.7, 0.2, -0.1, -0.5, -0.9, -1.4, -2.0, -2.6, -3.2],
        dtype=torch.float32,
    )
    vocab = int(base_logits.shape[0])
    n_samples = 40000

    for temp in (0.7, 1.0, 1.5):
        rng = torch.Generator().manual_seed(int(temp * 1000))
        batch_logits = base_logits.unsqueeze(0).expand(n_samples, vocab).contiguous()
        saved_copy = batch_logits.clone()
        with monkeypatch.context() as mp:
            with _forbid_host_sync(mp):
                toks, probs = _sample_from_logits_gpu(
                    batch_logits,
                    temperature=temp,
                    top_p=1.0,
                    rng=rng,
                    return_probs=False,
                )
        assert probs is None
        assert torch.equal(batch_logits, saved_copy), "Caller fp32 logits must not be mutated"
        assert tuple(toks.shape) == (n_samples,)
        counts = torch.bincount(toks, minlength=vocab).float()
        emp = counts / float(n_samples)
        expected = torch.softmax(base_logits / temp, dim=-1)
        max_err = float((emp - expected).abs().max().item())
        tv_dist = float(0.5 * (emp - expected).abs().sum().item())
        assert max_err < 0.01, f"T={temp}: max_err={max_err:.5f}"
        assert tv_dist < 0.015, f"T={temp}: tv_dist={tv_dist:.5f}"

    # Verify NaN/+Inf/-Inf/extreme values across both float32 and bfloat16 with return_probs=False/True.
    for dt in (torch.float32, torch.bfloat16):
        bad = torch.zeros((6, 24), dtype=dt)
        bad[0].fill_(float("nan"))
        bad[1].fill_(float("-inf"))
        bad[2].fill_(float("inf"))
        bad[3, 4] = float("inf")
        bad[3, 9] = float("nan")
        bad[4].fill_(-1e4)
        bad[4, 11] = 1e4
        bad[5] = torch.linspace(-20.0, 20.0, 24, dtype=dt)

        for ret_p in (False, True):
            rng = torch.Generator().manual_seed(314)
            with monkeypatch.context() as mp:
                with _forbid_host_sync(mp):
                    toks, probs = _sample_from_logits_gpu(
                        bad, temperature=1.0, top_p=1.0, rng=rng, return_probs=ret_p
                    )
            assert tuple(toks.shape) == (6,)
            assert bool(((toks >= 0) & (toks < 24)).all().item())
            if ret_p:
                assert probs is not None
                assert torch.isfinite(probs).all()
                assert bool((probs >= 0.0).all().item())
                assert torch.allclose(probs.sum(dim=-1), torch.ones(6), atol=1e-5)
            else:
                assert probs is None


def test_fp8_lm_head_dispatch_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_apply_lm_head_valid and InklingMtpDrafter support per-row FP8 lm_head with kernel dispatch and fallback."""
    from mate.cuda_ext import _ops_inkling

    padded_v = 96
    valid_v = 88
    hidden_size = 64
    g = torch.Generator().manual_seed(2026)

    w_dense = torch.randn((padded_v, hidden_size), generator=g, dtype=torch.float32) * 0.4
    row_max = w_dense.abs().amax(dim=-1).clamp_min(1e-6)
    w_scale = (row_max / 448.0).to(torch.float32)
    w_fp8 = (w_dense / w_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_fp8_u8 = w_fp8.view(torch.uint8)
    bias_full = torch.randn((padded_v,), generator=g, dtype=torch.float32) * 0.05
    h_in = torch.randn((3, 2, hidden_size), generator=g, dtype=torch.float32)

    ref_no_bias = (
        torch.nn.functional.linear(h_in, w_fp8[:valid_v].float()) * w_scale[:valid_v]
    )
    ref_with_bias = ref_no_bias + bias_full[:valid_v]

    # 1) Graceful PyTorch fallback when inkling_fp8_gemv_fused is absent.
    monkeypatch.setattr(_ops_inkling, "inkling_fp8_gemv_fused", None, raising=False)

    out_tuple_fp8 = _apply_lm_head_valid((w_fp8, w_scale), h_in, valid_vocab_size=valid_v)
    out_tuple_u8 = _apply_lm_head_valid((w_fp8_u8, w_scale), h_in, valid_vocab_size=valid_v)
    assert torch.allclose(out_tuple_fp8, ref_no_bias, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_tuple_u8, ref_no_bias, atol=1e-5, rtol=1e-5)

    lin_fp8 = torch.nn.Linear(hidden_size, padded_v, bias=True)
    with torch.no_grad():
        lin_fp8.weight.copy_(w_dense)
        lin_fp8.bias.copy_(bias_full)
    lin_fp8.fp8_weight = w_fp8
    lin_fp8.fp8_scale = w_scale

    out_mod_fb = _apply_lm_head_valid(lin_fp8, h_in, valid_vocab_size=valid_v)
    assert torch.allclose(out_mod_fb, ref_with_bias, atol=1e-5, rtol=1e-5)

    # 2) Dispatch to inkling_fp8_gemv_fused when available.
    calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], bool]] = []

    def _fake_fp8_gemv(x_2d, wf, sc, bias=None):
        calls.append((tuple(x_2d.shape), tuple(wf.shape), tuple(sc.shape), bias is not None))
        w_f = (wf.view(torch.float8_e4m3fn) if wf.dtype == torch.uint8 else wf).to(x_2d.dtype)
        y = torch.nn.functional.linear(x_2d, w_f).float() * sc.float()
        if bias is not None:
            y = y + bias.float()
        return y.to(x_2d.dtype)

    monkeypatch.setattr(_ops_inkling, "inkling_fp8_gemv_fused", _fake_fp8_gemv, raising=False)

    out_disp_tuple = _apply_lm_head_valid((w_fp8, w_scale), h_in, valid_vocab_size=valid_v)
    out_disp_mod = _apply_lm_head_valid(lin_fp8, h_in, valid_vocab_size=valid_v)
    assert torch.allclose(out_disp_tuple, ref_no_bias, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_disp_mod, ref_with_bias, atol=1e-5, rtol=1e-5)
    pad_v = ((valid_v + 15) // 16) * 16
    assert calls == [
        ((6, hidden_size), (pad_v, hidden_size), (pad_v,), False),
        ((6, hidden_size), (pad_v, hidden_size), (pad_v,), True),
    ]

    # 3) End-to-end InklingMtpDrafter with pure (w_fp8, w_scale) tuple folds Markov head and matches eager.
    sd = _build_synthetic_mtp_state_dict(
        hidden_size=hidden_size,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        padded_vocab_size=padded_v,
        markov_rank=16,
        dtype=torch.float32,
        seed=2027,
    )
    mtp_path = tmp_path / "mtp_fp8.safetensors"
    safetensors_save_file(sd, str(mtp_path))
    embed_w = torch.randn((padded_v, hidden_size), generator=g, dtype=torch.float32) * 0.2

    drafter = InklingMtpDrafter.from_safetensors(
        mtp_path,
        embed_weight=embed_w,
        lm_head=(w_fp8, w_scale),
        device="cpu",
        dtype=torch.float32,
        vocab_size=valid_v,
        sliding_window_size=6,
    )
    assert drafter.markov_head._fold_weight is not None
    assert tuple(drafter.markov_head._fold_weight.shape) == (padded_v, 16)

    prefix = torch.randn((2, 6, 4, hidden_size), generator=g)
    anchors = torch.tensor([3, 17], dtype=torch.long)

    calls.clear()
    drafter.append_context(prefix)
    eager_ids, eager_logits = drafter.draft_block(anchors, None, num_draft_tokens=5, temperature=0.0)
    assert len(calls) == 1

    drafter.reset()
    drafter.capture_draft_graph(batch_size=2, block_len=8, max_ctx_len=32)
    calls.clear()
    drafter.append_context_gpu(prefix)
    fast_ids, fast_logits = drafter.draft_block_gpu(
        anchors, None, num_draft_tokens=5, temperature=0.0
    )
    assert len(calls) == 1
    assert torch.equal(fast_ids, eager_ids)
    assert float((fast_logits - eager_logits).abs().max().item()) < 1e-4

