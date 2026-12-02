"""Unit tests for fast NativeMTPDrafter greedy drafting (screened_lm_head + zero-sync graph loop)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file
from torch import nn

from mate.screened_lm_head import ScreenedBF16LMHead
from mate.speculative import NativeMTPDrafter, _StateDictMTPLayer


def _make_qwen38_mtp_state_dict(
    *,
    hidden_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    intermediate_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def _w(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype=dtype)

    def _n(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.05 * torch.randn(shape, generator=g, dtype=torch.float32)).to(dtype=dtype)

    q_out = 2 * num_heads * head_dim
    kv_out = num_kv_heads * head_dim
    o_in = num_heads * head_dim

    return {
        "mtp.fc.weight": _w((hidden_size, 2 * hidden_size)),
        "mtp.pre_fc_norm_embedding.weight": _n((hidden_size,)),
        "mtp.pre_fc_norm_hidden.weight": _n((hidden_size,)),
        "mtp.norm.weight": _n((hidden_size,)),
        "mtp.layers.0.input_layernorm.weight": _n((hidden_size,)),
        "mtp.layers.0.post_attention_layernorm.weight": _n((hidden_size,)),
        "mtp.layers.0.self_attn.q_proj.weight": _w((q_out, hidden_size)),
        "mtp.layers.0.self_attn.k_proj.weight": _w((kv_out, hidden_size)),
        "mtp.layers.0.self_attn.v_proj.weight": _w((kv_out, hidden_size)),
        "mtp.layers.0.self_attn.o_proj.weight": _w((hidden_size, o_in)),
        "mtp.layers.0.self_attn.q_norm.weight": _n((head_dim,)),
        "mtp.layers.0.self_attn.k_norm.weight": _n((head_dim,)),
        "mtp.layers.0.mlp.gate_proj.weight": _w((intermediate_size, hidden_size)),
        "mtp.layers.0.mlp.up_proj.weight": _w((intermediate_size, hidden_size)),
        "mtp.layers.0.mlp.down_proj.weight": _w((hidden_size, intermediate_size)),
    }


class _CountingLinear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.linear = linear
        self.weight = linear.weight
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.linear(x)


class _MockScreenedLMHead(nn.Module):
    """Exact mock of ScreenedBF16LMHead tracking forward_argmax calls and out_tok writes."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.weight = linear.weight
        self.vocab_size = int(linear.weight.shape[0])
        self.argmax_calls = 0
        self.dense_calls = 0
        self.out_tok_ptrs: list[int] = []

    @torch.no_grad()
    def forward_argmax(
        self,
        x: torch.Tensor,
        *,
        out_tok: torch.Tensor | None = None,
        out_logit: torch.Tensor | None = None,
        survivor_count_out: torch.Tensor | None = None,
        survivor_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del survivor_buf
        self.argmax_calls += 1
        x_2d = x.reshape(-1, self.weight.shape[1]).to(dtype=self.weight.dtype)
        logits = F.linear(x_2d, self.weight).to(torch.float32)
        vals, idxs = logits.max(dim=-1)
        toks = idxs.to(torch.int64)
        counts = torch.full((x_2d.shape[0],), 8, dtype=torch.int32, device=x.device)
        if out_tok is not None:
            self.out_tok_ptrs.append(out_tok.data_ptr())
            out_tok[: toks.numel()].copy_(toks)
            toks = out_tok
        if out_logit is not None:
            out_logit[: vals.numel()].copy_(vals)
            vals = out_logit
        if survivor_count_out is not None:
            survivor_count_out[: counts.numel()].copy_(counts)
            counts = survivor_count_out
        return toks, vals, counts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.dense_calls += 1
        return F.linear(x.to(dtype=self.weight.dtype), self.weight)


class _FakeStaticStepGraph:
    """CPU stand-in for torch.cuda.CUDAGraph replaying _run_layer_static_step_tok into static buffers."""

    def __init__(self, drafter: NativeMTPDrafter, layer: _StateDictMTPLayer) -> None:
        self.drafter = drafter
        self.layer = layer
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        assert self.drafter._cg_tok_in is not None
        assert self.drafter._cg_hidden_in is not None
        assert self.drafter._cg_pos_in is not None
        assert self.drafter._cg_k_pos is not None
        assert self.drafter._cg_next_hidden_out is not None
        assert self.drafter._cg_head_hidden_out is not None
        nh, hh = self.drafter._run_layer_static_step_tok(
            self.layer,
            self.drafter._cg_tok_in,
            self.drafter._cg_hidden_in,
            self.drafter._cg_pos_in,
            self.drafter._cg_k_pos,
        )
        self.drafter._cg_next_hidden_out.copy_(nh)
        self.drafter._cg_head_hidden_out.copy_(hh)


def _setup_fake_static_graph(drafter: NativeMTPDrafter, h_sample: torch.Tensor) -> _FakeStaticStepGraph:
    layer = drafter.mtp_layers[0]
    assert isinstance(layer, _StateDictMTPLayer)
    attn = layer.self_attn
    assert attn is not None
    device = h_sample.device
    max_seq = attn.max_seq_len
    kv_dtype = attn._compute_dtype(h_sample.dtype)
    if attn.kv_ring._k_buf is None:
        attn.kv_ring._k_buf = torch.zeros(
            (1, attn.num_kv_heads, max_seq, attn.head_dim), device=device, dtype=kv_dtype
        )
        attn.kv_ring._v_buf = torch.zeros(
            (1, attn.num_kv_heads, max_seq, attn.head_dim), device=device, dtype=kv_dtype
        )

    drafter._cg_embed_in_graph = True
    drafter._cg_tok_in = torch.zeros((1, 1), dtype=torch.long, device=device)
    drafter._cg_hidden_in = torch.empty_like(h_sample)
    drafter._cg_pos_in = torch.zeros((1,), dtype=torch.long, device=device)
    drafter._cg_k_pos = torch.arange(max_seq, dtype=torch.long, device=device)
    drafter._cg_one = torch.ones((1,), dtype=torch.long, device=device)
    drafter._cg_draft_out = torch.empty((16,), dtype=torch.long, device=device)
    drafter._cg_out_logit = torch.empty((1,), dtype=torch.float32, device=device)
    drafter._cg_surv_count = torch.empty((1,), dtype=torch.int32, device=device)
    drafter._cg_next_hidden_out = torch.empty_like(h_sample)
    drafter._cg_head_hidden_out = torch.empty_like(h_sample)
    drafter._cg_dtype = h_sample.dtype
    drafter._cg_device = device
    fake_graph = _FakeStaticStepGraph(drafter, layer)
    drafter._step_graph = fake_graph
    return fake_graph


@pytest.mark.parametrize("k", [1, 3, 4])
def test_screened_lm_head_greedy_matches_dense_and_skips_dense_head(k: int) -> None:
    hidden = 64
    vocab = 128
    torch.manual_seed(17)
    sd = _make_qwen38_mtp_state_dict(hidden_size=hidden, dtype=torch.float32)
    emb = nn.Embedding(vocab, hidden)
    raw_head = nn.Linear(hidden, vocab, bias=False)
    counting_head = _CountingLinear(raw_head)
    mock_screened = _MockScreenedLMHead(raw_head)

    prefill_ids = [2, 7, 15, 31]
    prefill_h = torch.randn(1, len(prefill_ids), hidden)
    last_h = torch.randn(1, 1, hidden)

    ref_drafter = NativeMTPDrafter(
        mtp_state_dict=sd,
        embed_tokens=emb,
        lm_head=raw_head,
        qwen35_norm=True,
        max_seq_len=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        partial_rotary_factor=0.25,
    )
    fast_drafter = NativeMTPDrafter(
        mtp_state_dict=sd,
        embed_tokens=emb,
        lm_head=counting_head,
        screened_lm_head=mock_screened,
        qwen35_norm=True,
        max_seq_len=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        partial_rotary_factor=0.25,
    )

    ref_drafter.sync_prefill_kv(prefill_ids, prefill_h)
    fast_drafter.sync_prefill_kv(prefill_ids, prefill_h)

    ref_toks, _ref_dists = ref_drafter.propose_with_dists(9, last_h, k=k, temperature=0.0)
    fast_toks, fast_dists = fast_drafter.propose_with_dists(9, last_h, k=k, temperature=0.0)

    assert fast_toks == ref_toks
    assert len(fast_dists) == k
    assert [d.token_id for d in fast_dists] == ref_toks
    assert all(d.is_point_mass and d.prob_of_token == 1.0 for d in fast_dists)
    assert mock_screened.argmax_calls == k
    assert counting_head.calls == 0
    assert fast_drafter.kv_seq_len == len(prefill_ids) + k


def test_screened_lm_head_falls_back_to_dense_when_temperature_positive() -> None:
    hidden = 64
    vocab = 96
    torch.manual_seed(29)
    sd = _make_qwen38_mtp_state_dict(hidden_size=hidden, dtype=torch.float32)
    emb = nn.Embedding(vocab, hidden)
    raw_head = nn.Linear(hidden, vocab, bias=False)
    counting_head = _CountingLinear(raw_head)
    mock_screened = _MockScreenedLMHead(raw_head)

    drafter = NativeMTPDrafter(
        mtp_state_dict=sd,
        embed_tokens=emb,
        lm_head=counting_head,
        screened_lm_head=mock_screened,
        qwen35_norm=True,
        max_seq_len=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
    )
    last_h = torch.randn(1, 1, hidden)
    rng = torch.Generator().manual_seed(77)
    toks, dists = drafter.propose_with_dists(3, last_h, k=3, temperature=0.8, top_p=0.9, rng=rng)

    assert len(toks) == 3
    assert len(dists) == 3
    assert all(not d.is_point_mass and d.full_probs is not None for d in dists)
    assert mock_screened.argmax_calls == 0
    assert counting_head.calls == 3


@pytest.mark.parametrize("k", [1, 3, 4])
@pytest.mark.parametrize("use_screened", [True, False])
def test_zero_sync_static_graph_greedy_loop_exact_parity(k: int, use_screened: bool) -> None:
    hidden = 64
    vocab = 128
    torch.manual_seed(41)
    sd = _make_qwen38_mtp_state_dict(hidden_size=hidden, dtype=torch.float32)
    emb = nn.Embedding(vocab, hidden)
    raw_head = nn.Linear(hidden, vocab, bias=False)
    counting_head = _CountingLinear(raw_head)
    mock_screened = _MockScreenedLMHead(raw_head) if use_screened else None

    prefill_ids = [1, 5, 11]
    prefill_h = torch.randn(1, len(prefill_ids), hidden)
    last_h = torch.randn(1, 1, hidden)

    ref_drafter = NativeMTPDrafter(
        mtp_state_dict=sd,
        embed_tokens=emb,
        lm_head=raw_head,
        qwen35_norm=True,
        max_seq_len=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        partial_rotary_factor=0.25,
    )
    graph_drafter = NativeMTPDrafter(
        mtp_state_dict=sd,
        embed_tokens=emb,
        lm_head=counting_head,
        screened_lm_head=mock_screened,
        qwen35_norm=True,
        max_seq_len=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        partial_rotary_factor=0.25,
    )

    ref_drafter.sync_prefill_kv(prefill_ids, prefill_h)
    graph_drafter.sync_prefill_kv(prefill_ids, prefill_h)

    fake_graph = _setup_fake_static_graph(graph_drafter, last_h)
    layer = graph_drafter.mtp_layers[0]
    assert isinstance(layer, _StateDictMTPLayer)

    ref_toks, _ = ref_drafter.propose_with_dists(6, last_h, k=k, temperature=0.0)
    fast_toks, fast_dists = graph_drafter._run_greedy_graph_loop(layer, 6, last_h, k)

    assert fast_toks == ref_toks
    assert len(fast_dists) == k
    assert [d.token_id for d in fast_dists] == ref_toks
    assert fake_graph.replays == k
    assert graph_drafter.kv_seq_len == len(prefill_ids) + k

    if use_screened:
        assert mock_screened is not None
        assert mock_screened.argmax_calls == k
        assert counting_head.calls == 0
        assert graph_drafter._cg_tok_in is not None
        # Verify forward_argmax wrote directly into the static _cg_tok_in buffer (zero extra copy).
        assert mock_screened.out_tok_ptrs == [graph_drafter._cg_tok_in.data_ptr()] * k
    else:
        assert counting_head.calls == k

    # Verify rollback via crop() and reset() keeps kv_seq_len consistent.
    graph_drafter.crop(len(prefill_ids))
    assert graph_drafter.kv_seq_len == len(prefill_ids)
    graph_drafter.reset()
    assert graph_drafter.kv_seq_len == 0


def test_from_safetensors_accepts_real_screened_bf16_lm_head(tmp_path: Path) -> None:
    hidden = 64
    vocab = 96
    torch.manual_seed(53)
    sd = _make_qwen38_mtp_state_dict(hidden_size=hidden, dtype=torch.bfloat16)
    st_save_file(sd, str(tmp_path / "mtp_drafter.safetensors"))
    cfg = {
        "model_type": "qwen3_8",
        "hidden_size": hidden,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "rope_parameters": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    emb = nn.Embedding(vocab, hidden).to(dtype=torch.bfloat16)
    head = nn.Linear(hidden, vocab, bias=False).to(dtype=torch.bfloat16)
    screened = ScreenedBF16LMHead.from_linear(head, group_size=32)

    drafter_dense = NativeMTPDrafter.from_safetensors(
        tmp_path,
        device="cpu",
        dtype=torch.bfloat16,
        embed_tokens=emb,
        lm_head=head,
        max_seq_len=64,
    )
    drafter_screened = NativeMTPDrafter.from_safetensors(
        tmp_path,
        device="cpu",
        dtype=torch.bfloat16,
        embed_tokens=emb,
        lm_head=head,
        screened_lm_head=screened,
        max_seq_len=64,
    )
    assert drafter_screened.screened_lm_head is screened

    last_h = torch.randn(1, 1, hidden, dtype=torch.bfloat16)
    assert drafter_screened.propose(4, last_h, k=3, temperature=0.0) == drafter_dense.propose(
        4, last_h, k=3, temperature=0.0
    )


def test_screened_lm_head_respects_valid_vocab_size_masking() -> None:
    hidden = 64
    padded_vocab = 64
    valid_vocab = 32
    torch.manual_seed(61)
    sd = _make_qwen38_mtp_state_dict(hidden_size=hidden, dtype=torch.float32)
    emb = nn.Embedding(padded_vocab, hidden)
    raw_head = nn.Linear(hidden, padded_vocab, bias=False)
    # Bias padded rows [32..63] to dominate if unmasked.
    with torch.no_grad():
        raw_head.weight[:valid_vocab].mul_(0.01)
        raw_head.weight[valid_vocab:].fill_(5.0)
    counting_head = _CountingLinear(raw_head)
    mock_screened = _MockScreenedLMHead(raw_head)

    drafter = NativeMTPDrafter(
        mtp_state_dict=sd,
        embed_tokens=emb,
        lm_head=counting_head,
        screened_lm_head=mock_screened,
        valid_vocab_size=valid_vocab,
        qwen35_norm=True,
        max_seq_len=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
    )
    toks = drafter.propose(1, torch.ones(1, 1, hidden), k=2, temperature=0.0)
    assert all(0 <= t < valid_vocab for t in toks)
    assert mock_screened.argmax_calls == 0
    assert counting_head.calls == 2
