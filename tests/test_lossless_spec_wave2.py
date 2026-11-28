"""Tests for Pre-Gate-2 lossless speculative decoding upgrades (SAM, AgSpec, Token Recycling,
DLoop, MoE Expert-Union Guard, D-Cut batch pruning, hidden-state taps, and FP32/BF16 exactness).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from mate.fast_decode import FastDecodeRunner
from mate.hybrid_decode import HybridFastDecodeRunner
from mate.server import MateEngine
from mate.speculative import (
    AdaptiveMBudgetConfig,
    AdaptiveMBudgetController,
    AgSpecIndex,
    DFlash2Config,
    DFlash2Drafter,
    NativeMTPDrafter,
    SAMSpeculator,
    TokenRecyclingSpeculator,
    UnifiedSpeculatorRouter,
    UnifiedSpeculatorRouterConfig,
    lossless_verify_tree,
)


class _SimpleTokenizer:
    eos_token_id = None

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = [max(1, ord(c) % 127) for c in text] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(32 + (int(t) % 95)) for t in token_ids)


def _make_tiny_qwen3(seed: int = 13, vocab_size: int = 128) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    return Qwen3ForCausalLM(cfg).eval()


def test_sam_speculator_dynamic_and_static_longest_match() -> None:
    sam = SAMSpeculator(min_match_len=2)
    sam.add_static_tokens([10, 20, 30, 40, 50, 60])
    sam.observe_tokens([1, 2, 3, 10, 20, 30])
    draft, mlen = sam.propose(max_draft=4)
    assert mlen == 3
    assert draft == [40, 50, 60]

    # Dynamic stream match should override when longer than static match.
    sam.reset_request(clear_static=False)
    sam.observe_tokens([7, 8, 9, 11, 12, 13, 99, 7, 8, 9, 11])
    draft2, mlen2 = sam.propose(max_draft=3)
    assert mlen2 == 4
    assert draft2 == [12, 13, 99]


def test_agspec_emission_diff_indexing_and_online_cap_scaling() -> None:
    def char_encode(s: str) -> list[int]:
        return [ord(ch) for ch in s]

    ag = AgSpecIndex(min_match_len=3, min_cap=2, max_cap=12, init_cap=4, alpha=2.0)
    src = "def add(x, y):\n    return x + y\n"
    added = ag.add_workspace_text(src, char_encode, emit_diff_variants=True, separator_token=0)
    assert added > len(src) * 2

    # Agent emits unified-diff '+' prefix line; AgSpec must match without prefix mismatch.
    prefix = "+def add(x,"
    ag.observe_tokens(char_encode(prefix))
    draft, mlen = ag.propose()
    assert mlen >= len(prefix)
    assert "".join(chr(t) for t in draft) == " y):"

    # Online feedback scales cap up on full accepts and down on rejections.
    cap_before = ag.current_cap
    for _ in range(4):
        ag.on_verify(k_drafted=4, n_accepted=4)
    assert ag.current_cap > cap_before
    high_cap = ag.current_cap
    for _ in range(6):
        ag.on_verify(k_drafted=6, n_accepted=0)
    assert ag.current_cap < high_cap


def test_token_recycling_ram_bound_and_bfs_tree() -> None:
    tr = TokenRecyclingSpeculator(top_k=8, table_slots=65536, max_nodes=8, max_depth=3)
    # 65536 * (1 + 8) * 4 bytes = 2.25 MiB strict cap even for 262K vocabs.
    assert tr.ram_bytes <= int(2.3 * 1024 * 1024)

    logits = torch.zeros((3, 64), dtype=torch.float32)
    # Token 5 -> [10, 11, 12], Token 10 -> [20, 21], Token 11 -> [30, 31]
    logits[0, 10] = 5.0
    logits[0, 11] = 4.0
    logits[0, 12] = 3.0
    logits[1, 20] = 6.0
    logits[1, 21] = 5.0
    logits[2, 30] = 6.0
    logits[2, 31] = 5.0
    tr.update_from_logits([5, 10, 11], logits)

    tree = tr.propose_tree(anchor_tok=5, max_nodes=8, max_depth=3)
    assert tree.num_nodes == 8
    assert tree.token_ids[0] == 5
    # Depth-1 children of root should be top-3 successors of 5: 10, 11, 12.
    assert [tree.token_ids[c] for c in tree.children[0]] == [10, 11, 12]
    # Topological ordering invariant: every parent index < child index.
    for idx in range(1, tree.num_nodes):
        assert 0 <= tree.parent_indices[idx] < idx
    assert tree.ancestor_mask.shape == (8, 8)
    assert bool(tree.ancestor_mask[0, 0].item())


def test_moe_expert_union_guard_and_dcut_batch_pruning() -> None:
    dense_ctrl = AdaptiveMBudgetController(
        AdaptiveMBudgetConfig(
            allowed_m=(1, 2, 4, 6, 8, 16),
            num_experts=1,
            init_accept_rate=0.92,
        )
    )
    moe_ctrl = AdaptiveMBudgetController(
        AdaptiveMBudgetConfig(
            allowed_m=(1, 2, 4, 6, 8, 16),
            num_experts=64,
            top_k_experts=8,
            moe_weight_frac=0.65,
            temporal_overlap=0.25,
            moe_divergence_cap=4,
            moe_divergence_ratio_threshold=1.8,
            init_accept_rate=0.92,
        )
    )
    assert dense_ctrl.select_m() >= 8
    assert moe_ctrl.select_m() <= 4

    # D-Cut cross-request prefix-product pruning: high-conf request gets deeper verify width.
    confs = [
        [0.95, 0.95, 0.95, 0.95],  # high-confidence request 0
        [0.20, 0.20, 0.20, 0.20],  # low-confidence request 1
        [0.80, 0.80, 0.40, 0.20],  # medium-confidence request 2
    ]
    widths = AdaptiveMBudgetController.prune_batch_dcut(confs, total_verify_token_budget=9)
    assert len(widths) == 3
    assert sum(widths) <= 9
    assert all(w >= 1 for w in widths)
    assert widths[0] > widths[1]
    assert widths[2] >= widths[1]


def test_dloop_multi_stage_drafting_gate() -> None:
    torch.manual_seed(7)
    cfg = DFlash2Config(
        vocab_size=32,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=64,
        block_size=4,
        window_size=64,
    )
    emb = torch.nn.Embedding(32, 32)
    head = torch.nn.Linear(32, 32, bias=False)
    drafter = DFlash2Drafter(cfg, embed_tokens=emb, lm_head=head).eval()
    router = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=False,
            use_tree_verify=False,
            enable_dloop=True,
            dloop_max_extra_stages=2,
            dloop_conf_threshold=0.0,  # force DLoop multi-stage unroll for deterministic test
            max_verify_len=12,
        ),
        block_drafter=drafter,
        budget_controller=AdaptiveMBudgetController(
            AdaptiveMBudgetConfig(allowed_m=(1, 2, 4, 8, 12), init_accept_rate=0.95)
        ),
    )
    router.observe_tokens([1, 2, 3], target_features=(torch.randn(1, 3, 32),))
    prop = router.propose_route(last_token=3, max_k=9, temperature=0.0)
    # Single block_size=4 stage emits at most 3 tokens; DLoop extends past 3 into 6..9.
    assert len(prop.draft_tokens) > 3
    assert router.dloop_extra_stages >= 1


def test_fast_decode_fp32_exact_parity_and_bf16_kld_gate() -> None:
    """arXiv:2609.15504 CI Gate: 100% FP32 exact greedy parity + BF16 logit KLD < 1e-4."""
    model = _make_tiny_qwen3(seed=21, vocab_size=128)
    prompt = [4, 7, 11, 4, 7, 11, 15, 19, 4, 7]

    # Reference M=1 FP32 greedy trajectory.
    runner_ar = FastDecodeRunner(model, tokenizer=_SimpleTokenizer(), max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)
    ref_out = runner_ar.generate(prompt, max_new_tokens=20, temperature=0.0, speculative=None)
    ref_ids = ref_out["token_ids"]

    # 1. UnifiedSpeculatorRouter with SAM + Token Recycling BFS tree verify (non-contiguous KV paths).
    router_tree = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=True,
            use_token_recycling=True,
            use_tree_verify=True,
            max_verify_len=8,
            enable_async_tier1=True,
        )
    )
    runner_tree = FastDecodeRunner(model, tokenizer=_SimpleTokenizer(), max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)
    tree_out = runner_tree.generate(prompt, max_new_tokens=20, temperature=0.0, speculator=router_tree)
    assert tree_out["token_ids"] == ref_ids
    assert router_tree.total_drafted > 0

    # 2. UnifiedSpeculatorRouter with Token Recycling ONLY (forces non-contiguous BFS tree compaction).
    router_tr = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=True,
            use_tree_verify=True,
            suffix_min_match_len=99,
            suffix_max_ngram=99,
            max_verify_len=8,
        )
    )
    # Seed non-contiguous second-branch match: ref_ids[0] -> [wrong, ref_ids[1], wrong2]
    assert router_tr.token_recycler is not None
    orig_reset = router_tr.reset

    def _reset_and_seed() -> None:
        orig_reset()
        wrong_a = (ref_ids[1] + 1) % 128
        wrong_b = (ref_ids[1] + 2) % 128
        router_tr.token_recycler.update_row(ref_ids[0], [wrong_a, ref_ids[1], wrong_b])
        router_tr.token_recycler.update_row(ref_ids[1], [ref_ids[2], (ref_ids[2] + 1) % 128])

    router_tr.reset = _reset_and_seed  # type: ignore[method-assign]
    runner_tr = FastDecodeRunner(model, tokenizer=_SimpleTokenizer(), max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)
    tr_out = runner_tr.generate(prompt, max_new_tokens=20, temperature=0.0, speculator=router_tr)
    assert tr_out["token_ids"] == ref_ids
    assert router_tr.token_recycling_hits > 0

    # 3. UnifiedSpeculatorRouter with DFlash2Drafter + opt-in multi-layer hidden-state taps + DLoop.
    df_cfg = DFlash2Config(
        vocab_size=128,
        hidden_size=64,
        num_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        block_size=4,
        target_layer_ids=(0, 1),
        window_size=128,
    )
    df_drafter = DFlash2Drafter(
        df_cfg,
        embed_tokens=model.model.embed_tokens,
        lm_head=model.lm_head,
    ).eval()
    router_df = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=False,
            suffix_min_match_len=99,
            suffix_max_ngram=99,
            enable_dloop=True,
            dloop_conf_threshold=0.0,
            max_verify_len=8,
        ),
        block_drafter=df_drafter,
    )
    runner_df = FastDecodeRunner(model, tokenizer=_SimpleTokenizer(), max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)
    df_out = runner_df.generate(prompt, max_new_tokens=16, temperature=0.0, speculator=router_df)
    assert df_out["token_ids"] == ref_ids[:16]
    assert router_df.tier_counts[2] > 0

    # 4. BF16 Logit-KLD Gate (arXiv:2609.15504): verify tree logits match M=1 sequential logits.
    model_bf16 = _make_tiny_qwen3(seed=21, vocab_size=128).to(torch.bfloat16)
    r_m1 = FastDecodeRunner(model_bf16, max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)
    r_m1.prefill(torch.tensor([prompt], dtype=torch.long))
    r_m1.decode_one(torch.tensor([[ref_ids[0]]], dtype=torch.long), pos=len(prompt))
    l1 = r_m1.decode_one(torch.tensor([[ref_ids[1]]], dtype=torch.long), pos=len(prompt) + 1)

    r_tr = FastDecodeRunner(model_bf16, max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)
    r_tr.prefill(torch.tensor([prompt], dtype=torch.long))
    tr_spec = TokenRecyclingSpeculator(top_k=4, table_slots=256, max_nodes=4)
    tr_spec.update_row(ref_ids[0], [(ref_ids[1] + 1) % 128, ref_ids[1], (ref_ids[1] + 2) % 128])
    tree = tr_spec.propose_tree(ref_ids[0], max_nodes=4)
    v_logits = r_tr.verify_tokens(tree.token_tensor(), start_pos=len(prompt), ancestor_mask=tree.ancestor_mask)
    child_pos = tree.token_ids.index(ref_ids[1])
    p_m1 = F.softmax(l1[0].float(), dim=-1)
    p_tree = F.softmax(v_logits[0, child_pos].float(), dim=-1)
    kld = float(torch.sum(p_m1 * (torch.log(p_m1.clamp_min(1e-12)) - torch.log(p_tree.clamp_min(1e-12)))).item())
    assert kld < 1e-4, f"BF16 tree verify KLD too high: {kld}"


def test_hybrid_qwen35_router_tree_and_chain_exact_parity() -> None:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    torch.manual_seed(3)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    model = transformers_q35.Qwen3_5ForCausalLM(cfg).eval()
    prompt = [5, 11, 23, 5, 11, 23, 7, 19]

    ref_runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    ref_ids = ref_runner.generate(prompt, max_new_tokens=14, temperature=0.0)["token_ids"]

    router = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=True,
            use_token_recycling=True,
            use_tree_verify=True,
            max_verify_len=6,
        )
    )
    assert router.token_recycler is not None
    orig_reset = router.reset

    def _reset_and_seed() -> None:
        orig_reset()
        # Force non-contiguous tree branch match on GDN + full attention verify_tokens.
        router.token_recycler.update_row(ref_ids[0], [(ref_ids[1] + 1) % 128, ref_ids[1]])
        router.token_recycler.update_row(ref_ids[1], [ref_ids[2], (ref_ids[2] + 3) % 128])

    router.reset = _reset_and_seed  # type: ignore[method-assign]
    spec_runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    got_ids = spec_runner.generate(prompt, max_new_tokens=14, temperature=0.0, speculator=router)["token_ids"]
    assert got_ids == ref_ids
    assert router.total_drafted > 0
    assert router.token_recycling_hits > 0


def test_token_recycling_tree_t_gt_0_exact_target_distribution() -> None:
    """Monte Carlo verification that T>0 Token Recycling tree verify matches target p identically."""
    logits = torch.tensor(
        [
            [2.0, 1.2, 0.4, -0.5, -1.0, -1.5],
            [0.1, 1.8, 0.2, 0.0, -0.5, -0.8],
            [0.5, 0.2, 1.5, 0.1, -0.4, -0.9],
            [-0.2, 0.3, 0.1, 1.7, 0.0, -0.5],
        ],
        dtype=torch.float32,
    )
    tr = TokenRecyclingSpeculator(top_k=4, table_slots=64, max_nodes=4)
    tr.update_row(0, [1, 2, 3])
    tree = tr.propose_tree(anchor_tok=0, max_nodes=4)
    p_target = F.softmax(logits[0], dim=-1).numpy()

    counts = np.zeros(6, dtype=np.int64)
    n_trials = 6000
    rng = torch.Generator().manual_seed(12345)
    for _ in range(n_trials):
        ver = lossless_verify_tree(logits, tree, temperature=1.0, top_p=1.0, rng=rng)
        counts[ver.emitted_tokens[0]] += 1
    emp = counts / float(n_trials)
    tv_dist = 0.5 * float(np.abs(emp - p_target).sum())
    assert tv_dist < 0.03, f"T>0 tree marginal TV distance too high: {tv_dist}"


def test_server_routes_auto_speculative_through_step_backend() -> None:
    model = _make_tiny_qwen3(seed=29, vocab_size=128)
    tok = _SimpleTokenizer()
    runner = FastDecodeRunner(model, tokenizer=tok, max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)
    eng = MateEngine(
        model=model,
        tokenizer=tok,
        model_name="tiny-qwen3",
        backend=runner,
        speculative="auto",
        enable_continuous_batching=False,
    )
    chunks = list(eng.stream_generate("abcabcabc", max_tokens=10, temperature=0.0))
    assert len(chunks) >= 1
    assert "".join(c.text for c in chunks)
    assert chunks[-1].completion_tokens == 10
    assert getattr(eng, "_step_spec_router", None) is not None
