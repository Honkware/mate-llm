"""Sprint 2 Ticket U06 tests: Inkling-2-Mini L2 persistence and 7-draft DSpark block-tap CUDA graphs."""
from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mate.cuda_ext import _ops_inkling as ops_inkling
from mate.inkling_mtp import (
    InklingMtpConfig,
    InklingMtpDrafter,
    InklingMtpSpeculatorAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
INKLING_CUH = REPO_ROOT / "mate" / "csrc" / "mate_inkling_engine.cuh"
INKLING_CU = REPO_ROOT / "mate" / "csrc" / "mate_inkling_engine.cu"
OPS_INKLING_PY = REPO_ROOT / "mate" / "cuda_ext" / "_ops_inkling.py"
INKLING_MTP_PY = REPO_ROOT / "mate" / "inkling_mtp.py"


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
    seed: int = 2026,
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
    *,
    hidden_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    intermediate_size: int = 128,
    padded_vocab_size: int = 96,
    vocab_size: int = 92,
    markov_rank: int = 16,
    sliding_window_size: int = 8,
    block_size: int = 8,
    dtype: torch.dtype = torch.float32,
    seed: int = 2026,
) -> tuple[InklingMtpDrafter, InklingMtpDrafter]:
    g = torch.Generator().manual_seed(seed + 17)
    embed_w = (torch.randn((vocab_size, hidden_size), generator=g) * 0.1).to(dtype=dtype)
    lm_head_w = (torch.randn((vocab_size, hidden_size), generator=g) * 0.1).to(dtype=dtype)
    sd = _build_synthetic_mtp_state_dict(
        hidden_size=hidden_size,
        num_layers=3,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        padded_vocab_size=padded_vocab_size,
        markov_rank=markov_rank,
        num_taps=4,
        dtype=dtype,
        seed=seed,
    )
    cfg = InklingMtpConfig(
        hidden_size=hidden_size,
        num_hidden_layers=3,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        padded_vocab_size=padded_vocab_size,
        markov_rank=markov_rank,
        block_size=block_size,
        sliding_window_size=sliding_window_size,
    )
    d_eager = InklingMtpDrafter(
        cfg,
        embed_weight=embed_w.clone(),
        lm_head=lm_head_w.clone(),
        device="cpu",
        dtype=dtype,
    )
    d_static = InklingMtpDrafter(
        cfg,
        embed_weight=embed_w.clone(),
        lm_head=lm_head_w.clone(),
        device="cpu",
        dtype=dtype,
    )
    d_eager.load_mtp_state_dict(sd)
    d_static.load_mtp_state_dict(sd)
    return d_eager, d_static


def _check_balanced_delimiters(text: str) -> None:
    """Verify balanced (), [], {} ignoring C++ line/block comments and string literals."""
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    i = 0
    n = len(text)
    in_line_comment = False
    in_block_comment = False
    in_str = False
    in_char = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_char:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "'":
            in_char = True
            i += 1
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            assert stack and stack[-1] == pairs[ch], f"Unmatched delimiter {ch!r}"
            stack.pop()
        i += 1
    assert not stack, f"Unclosed delimiters: {stack}"


def test_u06_cuda_l2_persistence_source_and_delimiters() -> None:
    cuh_text = INKLING_CUH.read_text(encoding="utf-8")
    cu_text = INKLING_CU.read_text(encoding="utf-8")

    # Header declarations and include.
    assert "#include <cuda_runtime_api.h>" in cuh_text
    assert "mate_inkling_set_l2_persistence(" in cuh_text
    assert "mate_inkling_reset_l2_persistence(" in cuh_text
    assert "mate_cuda_inkling_set_l2_persistence(" in cuh_text
    assert "mate_cuda_inkling_reset_l2_persistence(" in cuh_text
    _check_balanced_delimiters(cuh_text)

    # Implementation tokens mirroring mate_gdn.cu + CUDA graph capture guard.
    for token in (
        "mate_inkling_set_l2_persistence(",
        "mate_inkling_reset_l2_persistence(",
        "mate_cuda_inkling_set_l2_persistence(",
        "mate_cuda_inkling_reset_l2_persistence(",
        "cudaDevAttrMaxPersistingL2CacheSize",
        "cudaLimitPersistingL2CacheSize",
        "cudaStreamAttrValue",
        "accessPolicyWindow",
        "cudaAccessPropertyPersisting",
        "cudaAccessPropertyStreaming",
        "cudaAccessPropertyNormal",
        "cudaStreamAttributeAccessPolicyWindow",
        "cudaStreamSetAttribute",
        "cudaStreamIsCapturing",
        "cudaStreamCaptureStatusNone",
        "cudaCtxResetPersistingL2Cache()",
        '"mate_cuda_inkling_set_l2_persistence"',
        '"mate_cuda_inkling_reset_l2_persistence"',
    ):
        assert token in cu_text, f"Missing expected L2 persistence token: {token}"

    # Verify balanced delimiters in the newly added L2 persistence & registration tail.
    l2_start = cu_text.index("cudaError_t mate_inkling_set_l2_persistence(")
    tail_src = "namespace mate_inkling {\n" + cu_text[l2_start:]
    _check_balanced_delimiters(tail_src)


def test_u06_python_l2_persistence_wrappers_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Optional L2 ops must not break has_inkling_engine_ops on older compiled builds.
    assert "mate_cuda_inkling_set_l2_persistence" not in ops_inkling._INKLING_OP_NAMES
    assert "mate_cuda_inkling_reset_l2_persistence" not in ops_inkling._INKLING_OP_NAMES
    assert "inkling_set_l2_persistence" in ops_inkling.__all__
    assert "inkling_reset_l2_persistence" in ops_inkling.__all__

    # Safe CPU / None / empty no-op fallback.
    cpu_t = torch.zeros((4, 16), dtype=torch.float32)
    assert ops_inkling.inkling_set_l2_persistence(cpu_t, hit_ratio=1.0) is False
    assert ops_inkling.inkling_set_l2_persistence(None, hit_ratio=0.5) is False
    assert ops_inkling.inkling_set_l2_persistence(torch.empty(0), hit_ratio=1.0) is False
    assert ops_inkling.inkling_reset_l2_persistence() is False

    # Verify dispatch + hit_ratio clamping against a mock CUDA extension.
    recorded: list[tuple[str, object]] = []

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    fake_ext = SimpleNamespace(
        mate_cuda_inkling_set_l2_persistence=lambda t, r: recorded.append(("set", (t.shape, r))),
        mate_cuda_inkling_reset_l2_persistence=lambda: recorded.append(("reset", None)),
    )
    monkeypatch.setattr(ops_inkling, "_use_direct_ext", lambda: True)
    monkeypatch.setattr(ops_inkling, "is_available", lambda: True)
    monkeypatch.setattr(ops_inkling, "get_cuda_ext", lambda: fake_ext)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    fake_t = torch.zeros((2, 8)).as_subclass(_FakeCudaTensor)
    assert ops_inkling.inkling_set_l2_persistence(fake_t, hit_ratio=2.5) is True
    assert ops_inkling.inkling_set_l2_persistence(fake_t, hit_ratio=-0.5) is True
    assert ops_inkling.inkling_reset_l2_persistence() is True
    assert recorded == [
        ("set", (torch.Size([2, 8]), 1.0)),
        ("set", (torch.Size([2, 8]), 0.0)),
        ("reset", None),
    ]


def test_u06_dspark_7draft_graph_block_tap_ingest_parity_with_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d_eager, d_static = _make_drafter_pair(block_size=8, seed=101)
    state = d_static.capture_dspark_7draft_graph(batch_size=1, max_ctx_len=64)

    assert state.block_len == 8
    assert state.num_draft_tokens == 7
    assert state.include_block_tap_ingest is True
    assert state.in_block_taps is not None and tuple(state.in_block_taps.shape) == (1, 8, 4, 64)
    assert state.in_block_pos is not None and tuple(state.in_block_pos.shape) == (1, 8)
    assert state.in_crop_seq_lens is not None and tuple(state.in_crop_seq_lens.shape) == (1,)

    # Seed initial 4-token prompt context identically in both drafters.
    g = torch.Generator().manual_seed(303)
    prompt_taps = torch.randn((1, 4, 4, 64), generator=g, dtype=torch.float32) * 0.2
    d_eager.append_context(prompt_taps, expected_batch=1)
    d_static.append_context_gpu(prompt_taps, expected_batch=1)

    # Verify-block of 8 tokens arrives at positions 4..11, and only 3 are accepted (rollback to 7).
    verify_taps = torch.randn((1, 8, 4, 64), generator=g, dtype=torch.float32) * 0.2
    anchor_id = 19

    # Eager reference: append 8 taps, crop to 7, draft 7 tokens.
    d_eager.append_context(verify_taps, expected_batch=1)
    d_eager.crop(7)
    eager_ids, eager_logits = d_eager.draft_block(
        torch.tensor([anchor_id], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.0,
    )

    # Static path must NOT fall back to eager append_context_gpu for t_new == block_len == 8.
    def _forbid_append(*args: object, **kwargs: object) -> None:
        raise AssertionError("draft_block_gpu unexpectedly fell back to append_context_gpu")

    monkeypatch.setattr(d_static, "append_context_gpu", _forbid_append)

    static_ids, static_logits = d_static.draft_block_gpu(
        torch.tensor([anchor_id], dtype=torch.long),
        verify_taps,
        pos_t=torch.tensor([4], dtype=torch.long),
        crop_seq_lens=torch.tensor([7], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.0,
    )

    assert d_static.context_len == 7
    assert torch.equal(static_ids, eager_ids)
    assert torch.allclose(static_logits, eager_logits, atol=1e-5, rtol=1e-5)


def test_u06_dspark_7draft_explicit_block_positions_and_no_rollback() -> None:
    d_eager, d_static = _make_drafter_pair(block_size=8, seed=202)
    d_static.capture_dspark_7draft_graph(batch_size=1, max_ctx_len=64)

    g = torch.Generator().manual_seed(404)
    prompt_taps = torch.randn((1, 3, 4, 64), generator=g, dtype=torch.float32) * 0.2
    d_eager.append_context(prompt_taps, expected_batch=1)
    d_static.append_context_gpu(prompt_taps, expected_batch=1)

    # Step 1: full 8-token block accepted without rollback (crop_seq_lens=None -> seq_len = 11).
    blk1 = torch.randn((1, 8, 4, 64), generator=g, dtype=torch.float32) * 0.2
    d_eager.append_context(blk1, expected_batch=1)
    eager_ids_1, eager_logits_1 = d_eager.draft_block(
        torch.tensor([7], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.0,
    )
    static_ids_1, static_logits_1 = d_static.draft_block_gpu(
        torch.tensor([7], dtype=torch.long),
        blk1,
        num_draft_tokens=7,
        temperature=0.0,
    )
    assert d_static.context_len == 11
    assert torch.equal(static_ids_1, eager_ids_1)
    assert torch.allclose(static_logits_1, eager_logits_1, atol=1e-5, rtol=1e-5)

    # Step 2: explicit block_positions [11..18] + pos_t=14 (rolled back seq_len = 14).
    blk2 = torch.randn((1, 8, 4, 64), generator=g, dtype=torch.float32) * 0.2
    d_eager.append_context(blk2, expected_batch=1)
    d_eager.crop(14)
    eager_ids_2, eager_logits_2 = d_eager.draft_block(
        torch.tensor([23], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.0,
    )
    v_pos = torch.arange(11, 19, dtype=torch.long).unsqueeze(0)
    static_ids_2, static_logits_2 = d_static.draft_block_gpu(
        torch.tensor([23], dtype=torch.long),
        blk2,
        block_positions=v_pos,
        pos_t=torch.tensor([14], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.0,
    )
    assert d_static.context_len == 14
    assert torch.equal(static_ids_2, eager_ids_2)
    assert torch.allclose(static_logits_2, eager_logits_2, atol=1e-5, rtol=1e-5)


def test_u06_dspark_7draft_batched_heterogeneous_rollback_and_stochastic() -> None:
    d_ref0, d_static = _make_drafter_pair(block_size=8, seed=505)
    _, d_ref1 = _make_drafter_pair(block_size=8, seed=505)
    d_static.capture_dspark_7draft_graph(batch_size=2, max_ctx_len=64)

    g = torch.Generator().manual_seed(606)
    p0 = torch.randn((1, 4, 4, 64), generator=g) * 0.2
    p1 = torch.randn((1, 4, 4, 64), generator=g) * 0.2
    d_ref0.append_context(p0, expected_batch=1)
    d_ref1.append_context(p1, expected_batch=1)
    d_static.append_context_gpu(torch.cat([p0, p1], dim=0), expected_batch=2)

    b0 = torch.randn((1, 8, 4, 64), generator=g) * 0.2
    b1 = torch.randn((1, 8, 4, 64), generator=g) * 0.2
    d_ref0.append_context(b0, expected_batch=1)
    d_ref0.crop(6)
    d_ref1.append_context(b1, expected_batch=1)
    d_ref1.crop(10)

    e_ids0, e_lg0 = d_ref0.draft_block(
        torch.tensor([5], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.0,
    )
    e_ids1, e_lg1 = d_ref1.draft_block(
        torch.tensor([11], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.0,
    )

    s_ids, s_lg = d_static.draft_block_gpu(
        torch.tensor([5, 11], dtype=torch.long),
        torch.cat([b0, b1], dim=0),
        pos_t=torch.tensor([4, 4], dtype=torch.long),
        crop_seq_lens=torch.tensor([6, 10], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.0,
        return_logits=True,
    )
    assert torch.equal(s_ids[0:1], e_ids0)
    assert torch.equal(s_ids[1:2], e_ids1)
    assert torch.allclose(s_lg[0:1], e_lg0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s_lg[1:2], e_lg1, atol=1e-5, rtol=1e-5)

    # Stochastic mode with block-tap ingest returns valid probability distributions.
    rng = torch.Generator().manual_seed(777)
    st_ids, st_probs = d_static.draft_block_gpu(
        torch.tensor([5, 11], dtype=torch.long),
        torch.cat([b0, b1], dim=0),
        pos_t=torch.tensor([4, 4], dtype=torch.long),
        crop_seq_lens=torch.tensor([6, 10], dtype=torch.long),
        num_draft_tokens=7,
        temperature=0.8,
        top_p=0.9,
        rng=rng,
        return_probs=True,
    )
    assert tuple(st_ids.shape) == (2, 7)
    assert tuple(st_probs.shape) == (2, 7, 92)
    assert torch.allclose(st_probs.sum(dim=-1), torch.ones((2, 7)), atol=1e-4)


def test_u06_speculator_adapter_propose_route_graph_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d_eager, d_static = _make_drafter_pair(block_size=8, seed=808)
    d_static.capture_dspark_7draft_graph(batch_size=1, max_ctx_len=64)

    ad_eager = InklingMtpSpeculatorAdapter(d_eager, max_draft_tokens=7)
    ad_static = InklingMtpSpeculatorAdapter(d_static, max_draft_tokens=7)

    # Spy on draft_block_gpu to confirm propose_route uses the graphed path when registered.
    calls: list[int] = []
    orig_draft_block_gpu = d_static.draft_block_gpu

    def _spy_draft_block_gpu(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(1)
        return orig_draft_block_gpu(*args, **kwargs)

    monkeypatch.setattr(d_static, "draft_block_gpu", _spy_draft_block_gpu)

    g = torch.Generator().manual_seed(909)
    # 1-token tap ingest via propose_route.
    taps_1 = torch.randn((1, 1, 4, 64), generator=g) * 0.2
    p_eager_1 = ad_eager.propose_route(last_token=12, max_k=7, target_features=taps_1)
    p_static_1 = ad_static.propose_route(last_token=12, max_k=7, target_features=taps_1)
    assert len(calls) == 1
    assert p_static_1.draft_tokens == p_eager_1.draft_tokens
    assert p_static_1.verify_m == 8
    assert all(abs(a - b) < 1e-4 for a, b in zip(p_static_1.confidences, p_eager_1.confidences))

    # 8-token verify-block tap ingest via propose_route.
    taps_8 = torch.randn((1, 8, 4, 64), generator=g) * 0.2
    p_eager_8 = ad_eager.propose_route(last_token=25, max_k=7, target_features=taps_8)
    p_static_8 = ad_static.propose_route(last_token=25, max_k=7, target_features=taps_8)
    assert len(calls) == 2
    assert p_static_8.draft_tokens == p_eager_8.draft_tokens
    assert len(p_static_8.draft_tokens) == 7
    assert all(abs(a - b) < 1e-4 for a, b in zip(p_static_8.confidences, p_eager_8.confidences))


def test_u06_dspark_7draft_clamps_out_of_range_crop_seq_lens() -> None:
    max_ctx_len = 32
    _, d_static = _make_drafter_pair(block_size=8, seed=919)
    state = d_static.capture_dspark_7draft_graph(batch_size=3, max_ctx_len=max_ctx_len)

    g = torch.Generator().manual_seed(920)
    prompt_taps = torch.randn((3, 4, 4, 64), generator=g, dtype=torch.float32) * 0.2
    d_static.append_context_gpu(prompt_taps, expected_batch=3)

    verify_taps = torch.randn((3, 8, 4, 64), generator=g, dtype=torch.float32) * 0.2
    bad_crops = torch.tensor([-5, 9, max_ctx_len + 25], dtype=torch.long)

    draft_ids, draft_logits = d_static.draft_block_gpu(
        torch.tensor([3, 7, 11], dtype=torch.long),
        verify_taps,
        pos_t=torch.tensor([4, 4, 4], dtype=torch.long),
        crop_seq_lens=bad_crops,
        num_draft_tokens=7,
        temperature=0.0,
        return_logits=True,
    )

    expected_clamped = torch.tensor([0, 9, max_ctx_len], dtype=torch.long)
    assert d_static._static_seq_lens_pool is not None
    assert torch.equal(d_static._static_seq_lens_pool[:3], expected_clamped)
    assert torch.equal(state.work_pos_t, expected_clamped)
    assert tuple(draft_ids.shape) == (3, 7)
    assert torch.isfinite(draft_logits).all()


def test_u06_block_tap_ingest_zero_host_sync_ast() -> None:
    src = textwrap.dedent(inspect.getsource(InklingMtpDrafter._execute_static_block_tap_ingest))
    tree = ast.parse(src)
    forbidden = {"item", "cpu", "tolist", "numpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, f"Forbidden host-sync call .{node.attr}()"


def test_u06_repo_hygiene_ascii_and_naming() -> None:
    owned_files = [
        INKLING_CUH,
        INKLING_CU,
        OPS_INKLING_PY,
        INKLING_MTP_PY,
        Path(__file__).resolve(),
    ]
    for path in owned_files:
        raw = path.read_bytes()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise AssertionError(f"Non-ASCII byte in {path}: {exc}") from exc
        assert "\u2014" not in text, f"Em dash found in {path}"
