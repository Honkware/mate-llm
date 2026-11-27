"""End-to-end tests for unified frontier HybridFastDecodeRunner architectures.

Covers:
1. Inkling-2-Mini looped 3-pass model (block attn res + rank-64 strict non-FMA controllers
   + no-RoPE d_rel rel-bias + dyn_conv4 + SiTU MoE + v_norm + sink_logit + sigmoid gate):
   48-visit schedule check, greedy M=1 vs verify_tokens(M=4) 100% exact token identity,
   and O(1) crop rollback parity.
2. Qwen3.8-Flash-Next hybrid model (GDN + QSA HyTopK sparse R4KV + HYPER_GR4 + TrellisMoEBlock
   + NGQ2 Engram/PLE prefetch + TreeWY verify + 3-tier Doorbell offload 0.000e+00 diff vs resident).
3. Hy4-Flash hybrid model (HYPER_IHC4 + MLA IndexPool FP4 cache + LatentMoE + Engram prefetch)
   plus DeepSeek-V4.1 HYPER_MEGA_MHC + CSA2 MLA end-to-end generation.
4. Qwen3.8-27B hybrid model (TreeWY GDN + H2-FP8 auto-selection + Multi-Query Tree-Mask R4KV
   + Bit-Exact Cauchy-Schwarz Screened LM-Head greedy parity).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.cuda_ext._ops_gdn import GDN_STATE_FP32, GDN_STATE_H2_FP8
from mate.cuda_ext._ops_gemv import screened_head_topk_i8
from mate.cuda_ext._ops_hyper import (
    HYPER_GR4,
    HYPER_IHC4,
    HYPER_INKLING_CTRL,
    HYPER_MEGA_MHC,
)
from mate.engram import ENGRAM_FMT_NGQ2, EngramPrefetchEngine, NGQ2Table
from mate.hybrid_decode import (
    HybridFastDecodeRunner,
    LoopExecutionConfig,
    _fwht_quantize_i8_cpu,
    is_hybrid_supported_model,
)
from mate.linear import TrellisLinear
from mate.moe import FreeTokenCoExecutor, RoleQuantPolicy, TrellisMoEBlock
from mate.offload_engine import (
    DoorbellOffloadEngine,
    ExpertsMateReader,
    ExpertsMateWriter,
    ThreeTierExpertStore,
)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class _RotaryEmb(nn.Module):
    def __init__(self, head_dim: int, max_pos: int = 128) -> None:
        super().__init__()
        half = head_dim // 2
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / max(half, 1)))
        t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del x
        p = pos.reshape(-1)
        return self.cos_cached[p].unsqueeze(0), self.sin_cached[p].unsqueeze(0)


class _SimpleSwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = F.silu
        with torch.no_grad():
            for m in (self.gate_proj, self.up_proj, self.down_proj):
                m.weight.normal_(0.0, 0.05, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _SimpleExpert(nn.Module):
    def __init__(self, in_dim: int, inter_dim: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, inter_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, in_dim, bias=False)
        with torch.no_grad():
            for m in (self.gate_proj, self.up_proj, self.down_proj):
                m.weight.normal_(0.0, 0.04, generator=gen)


class _SiTUMoE(nn.Module):
    def __init__(
        self,
        hidden: int,
        inter: int,
        num_experts: int,
        top_k: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.act_kind = 2
        self.gate_cap = 7.0
        self.up_cap = 7.0
        self.routing_mode = 0
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.routed_experts = nn.ModuleList(
            [_SimpleExpert(hidden, inter, gen) for _ in range(num_experts)]
        )
        self.shared_expert = _SimpleSwiGLUMLP(hidden, inter, gen)
        with torch.no_grad():
            self.router.weight.normal_(0.0, 0.1, generator=gen)


class _LatentMoE(nn.Module):
    def __init__(
        self,
        hidden: int,
        latent_dim: int,
        inter: int,
        num_experts: int,
        top_k: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.act_kind = 0
        self.routing_mode = 1
        self.route_scale = 1.5
        self.renorm = True
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.router_bias = nn.Parameter(torch.zeros(num_experts))
        self.latent_pre_proj = nn.Linear(hidden, latent_dim, bias=False)
        self.latent_post_proj = nn.Linear(latent_dim, hidden, bias=False)
        self.routed_experts = nn.ModuleList(
            [_SimpleExpert(latent_dim, inter, gen) for _ in range(num_experts)]
        )
        self.shared_expert = _SimpleSwiGLUMLP(hidden, inter, gen)
        self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
        with torch.no_grad():
            self.router.weight.normal_(0.0, 0.1, generator=gen)
            self.router_bias.normal_(0.0, 0.05, generator=gen)
            self.latent_pre_proj.weight.normal_(0.0, 0.05, generator=gen)
            self.latent_post_proj.weight.normal_(0.0, 0.05, generator=gen)
            self.shared_expert_gate.weight.normal_(0.0, 0.05, generator=gen)


class _GR4Hyper(nn.Module):
    def __init__(self, hidden: int, rank: int, n_branches: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_GR4
        self.num_branches = n_branches
        self.w_down = nn.Parameter(torch.empty(rank, n_branches * hidden))
        self.w_up = nn.Parameter(torch.empty(2 * n_branches + n_branches * n_branches, rank))
        self.b_pre = nn.Parameter(torch.zeros(n_branches))
        self.b_post = nn.Parameter(torch.zeros(n_branches))
        self.b_res = nn.Parameter(torch.zeros(n_branches, n_branches))
        self.alpha_scales = nn.Parameter(torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32))
        self.gate_act = 2
        with torch.no_grad():
            self.w_down.normal_(0.0, 0.03, generator=gen)
            self.w_up.normal_(0.0, 0.03, generator=gen)


class _IHC4Hyper(nn.Module):
    def __init__(self, hidden: int, n_branches: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_IHC4
        self.num_branches = n_branches
        self.phi_width = nn.Parameter(torch.empty(hidden, n_branches))
        self.phi_pre = nn.Parameter(torch.empty(hidden))
        self.phi_post = nn.Parameter(torch.empty(hidden))
        self.b_width = nn.Parameter(torch.zeros(n_branches, n_branches))
        self.b_pre = nn.Parameter(torch.zeros(n_branches))
        self.b_post = nn.Parameter(torch.zeros(n_branches))
        self.alpha_scales = nn.Parameter(torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32))
        self.sinkhorn_iters = 8
        self.convex_pre = True
        with torch.no_grad():
            self.phi_width.normal_(0.0, 0.03, generator=gen)
            self.phi_pre.normal_(0.0, 0.03, generator=gen)
            self.phi_post.normal_(0.0, 0.03, generator=gen)


class _MegaMHCHyper(nn.Module):
    def __init__(self, hidden: int, n_branches: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_MEGA_MHC
        self.num_branches = n_branches
        out_tot = 2 * n_branches + n_branches * n_branches
        self.phi_all = nn.Parameter(torch.empty(out_tot, n_branches * hidden))
        self.b_pre = nn.Parameter(torch.zeros(n_branches))
        self.b_post = nn.Parameter(torch.zeros(n_branches))
        self.b_res = nn.Parameter(torch.zeros(n_branches, n_branches))
        self.alpha_scales = nn.Parameter(torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32))
        self.phi_rms_weight = nn.Parameter(torch.ones(n_branches * hidden))
        self.sinkhorn_iters = 8
        with torch.no_grad():
            self.phi_all.normal_(0.0, 0.03, generator=gen)


class _InklingBlockAttnRes(nn.Module):
    def __init__(self, hidden: int, block_size: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_INKLING_CTRL
        self.block_size = block_size
        self.q_proj = nn.Parameter(torch.empty(hidden))
        self.key_norm_weight = nn.Parameter(torch.ones(hidden))
        self.attn_scale = float(hidden ** -0.5)
        with torch.no_grad():
            self.q_proj.normal_(0.0, 0.05, generator=gen)


class _InklingCrossPassCtrl(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mode = HYPER_INKLING_CTRL
        self.gate_rank = gate_rank
        self.w_f_down = nn.Parameter(torch.empty(4, gate_rank, 2 * hidden))
        self.w_f_up = nn.Parameter(torch.empty(4, gate_rank, hidden))
        self.w_g_down = nn.Parameter(torch.empty(4, gate_rank, 2 * hidden))
        self.w_g_up = nn.Parameter(torch.empty(4, gate_rank, hidden))
        self.b_f_up = nn.Parameter(torch.full((4, hidden), 0.5))
        self.b_g_up = nn.Parameter(torch.full((4, hidden), -0.5))
        with torch.no_grad():
            for p in (self.w_f_down, self.w_f_up, self.w_g_down, self.w_g_up):
                p.normal_(0.0, 0.03, generator=gen)


class _TinyGDN(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = 4
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(hidden, num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(hidden, num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, kernel_size=4, groups=self.conv_dim, bias=True
        )
        self.A_log = nn.Parameter(torch.full((num_v_heads,), -1.0))
        self.dt_bias = nn.Parameter(torch.full((num_v_heads,), -0.5))
        self.norm = _RMSNorm(head_v_dim)
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)
        with torch.no_grad():
            for m in (
                self.in_proj_qkv,
                self.in_proj_z,
                self.in_proj_a,
                self.in_proj_b,
                self.out_proj,
            ):
                m.weight.normal_(0.0, 0.05, generator=gen)
            self.conv1d.weight.normal_(0.0, 0.1, generator=gen)
            assert self.conv1d.bias is not None
            self.conv1d.bias.zero_()


class _TinyInklingAttn(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        d_rel: int,
        rel_extent: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.is_inkling_attn = True
        self.no_rope = True
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = float(head_dim ** -0.5)
        self.qk_l2_clip = 22.627416997969522
        self.rel_extent = rel_extent
        self.rel_l2_clip = 8.0
        self.v_norm_eps = 1e-6
        self.log_scale_n_floor = 8192
        self.log_scale_alpha = 0.1
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
        self.q_rel_proj = nn.Linear(hidden, num_heads * d_rel, bias=False)
        self.rel_table = nn.Parameter(torch.empty(rel_extent, d_rel))
        self.sink_logit = nn.Parameter(torch.full((num_heads,), -2.0))
        self.attn_gate_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.dyn_conv4_k_proj = nn.Linear(hidden, num_kv_heads * 4, bias=False)
        self.dyn_conv4_v_proj = nn.Linear(hidden, num_kv_heads * 4, bias=False)
        self.dyn_conv4_residual = True
        with torch.no_grad():
            for m in (
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.o_proj,
                self.q_rel_proj,
                self.attn_gate_proj,
                self.dyn_conv4_k_proj,
                self.dyn_conv4_v_proj,
            ):
                m.weight.normal_(0.0, 0.05, generator=gen)
            self.rel_table.normal_(0.0, 0.05, generator=gen)


class _TinySparseQSAAttn(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        h_idx_q: int,
        h_idx_k: int,
        d_idx: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.is_sparse_qsa = True
        self.csa2_mode = "hytopk"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = float(head_dim ** -0.5)
        self.h_idx_q = h_idx_q
        self.h_idx_k = h_idx_k
        self.d_idx = d_idx
        self.q_proj = nn.Linear(hidden, num_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
        self.q_idx_proj = nn.Linear(hidden, h_idx_q * d_idx, bias=False)
        self.k_idx_proj = nn.Linear(hidden, h_idx_k * d_idx, bias=False)
        self.idx_weights_proj = nn.Linear(hidden, h_idx_q, bias=False)
        with torch.no_grad():
            for m in (
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.o_proj,
                self.q_idx_proj,
                self.k_idx_proj,
                self.idx_weights_proj,
            ):
                m.weight.normal_(0.0, 0.05, generator=gen)


class _TinyMLAAttn(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        d_c: int,
        d_rope: int,
        csa2_mode: str,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.is_mla = True
        self.csa2_mode = csa2_mode
        self.num_heads = num_heads
        self.mla_d_c = d_c
        self.mla_d_rope = d_rope
        self.scaling = float((d_c + d_rope) ** -0.5)
        self.q_nope_proj = nn.Linear(hidden, num_heads * d_c, bias=False)
        self.q_pe_proj = nn.Linear(hidden, num_heads * d_rope, bias=False)
        self.c_kv_proj = nn.Linear(hidden, d_c, bias=False)
        self.kv_a_norm = _RMSNorm(d_c)
        self.k_pe_proj = nn.Linear(hidden, d_rope, bias=False)
        self.v_up_proj = nn.Linear(d_c, d_c, bias=False)
        self.o_proj = nn.Linear(num_heads * d_c, hidden, bias=False)
        self.attn_gate_proj = nn.Linear(hidden, num_heads * d_c, bias=False)
        with torch.no_grad():
            for m in (
                self.q_nope_proj,
                self.q_pe_proj,
                self.c_kv_proj,
                self.k_pe_proj,
                self.v_up_proj,
                self.o_proj,
                self.attn_gate_proj,
            ):
                m.weight.normal_(0.0, 0.05, generator=gen)


class _TinyFullAttn(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = float(head_dim ** -0.5)
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
        with torch.no_grad():
            for m in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                m.weight.normal_(0.0, 0.05, generator=gen)


class _TinyLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        *,
        layer_type: str,
        attn: nn.Module | None = None,
        linear_attn: nn.Module | None = None,
        mlp: nn.Module | None = None,
        pre_attn_hyper: nn.Module | None = None,
        post_attn_hyper: nn.Module | None = None,
        block_attn_res: nn.Module | None = None,
        cross_pass_ctrl: nn.Module | None = None,
        engram_proj: nn.Module | None = None,
        engram_gate: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = _RMSNorm(hidden)
        self.post_attention_layernorm = _RMSNorm(hidden)
        if attn is not None:
            self.self_attn = attn
        if linear_attn is not None:
            self.linear_attn = linear_attn
        if mlp is not None:
            self.mlp = mlp
        if pre_attn_hyper is not None:
            self.pre_attn_hyper = pre_attn_hyper
        if post_attn_hyper is not None:
            self.post_attn_hyper = post_attn_hyper
        if block_attn_res is not None:
            self.block_attn_res = block_attn_res
        if cross_pass_ctrl is not None:
            self.cross_pass_ctrl = cross_pass_ctrl
        if engram_proj is not None:
            self.engram_proj = engram_proj
        if engram_gate is not None:
            self.engram_gate = engram_gate


class _TinyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden: int,
        layers: list[nn.Module],
        rotary_emb: nn.Module,
        config: SimpleNamespace,
        gen: torch.Generator,
        *,
        trellis_lm_head: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab_size, hidden)
        inner.layers = nn.ModuleList(layers)
        inner.norm = _RMSNorm(hidden)
        inner.rotary_emb = rotary_emb
        self.model = inner
        lin_head = nn.Linear(hidden, vocab_size, bias=False)
        with torch.no_grad():
            inner.embed_tokens.weight.normal_(0.0, 0.1, generator=gen)
            lin_head.weight.normal_(0.0, 0.08, generator=gen)
        if trellis_lm_head:
            self.lm_head = TrellisLinear.from_linear(
                lin_head, bits=3, trellis_depth=8, seed=99, role="lm_head"
            )
        else:
            self.lm_head = lin_head


def _make_engram_engine(row_dim: int = 128, seed: int = 123) -> EngramPrefetchEngine:
    gen = torch.Generator().manual_seed(seed)
    weights = torch.randn((64, row_dim), generator=gen, dtype=torch.float32) * 0.05
    tbl = NGQ2Table.from_weights(weights, fmt=ENGRAM_FMT_NGQ2, tile_len=128, trellis_depth=8)
    return EngramPrefetchEngine(
        tbl,
        device="cpu",
        dtype=torch.float32,
        cache_max_rows=32,
        min_order=2,
        max_order=3,
        num_heads=2,
        combine_mode="mean",
    )


def test_inkling2_mini_full_frontier_looped_m1_vs_verify_m4_and_rollback() -> None:
    """Inkling-2-Mini 3-pass looped model (block attn res + rank-64 ctrl + dyn_conv4 + no-RoPE d_rel + SiTU MoE)."""
    # 1) Verify full 24-layer -> 48-visit Inkling loop_config parsing & slot allocation.
    lc48 = LoopExecutionConfig.from_model_config(
        SimpleNamespace(
            loop_config={
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "block_size": 6,
                "d_rel": 16,
            }
        ),
        num_layers=24,
    )
    assert lc48 is not None
    assert lc48.total_visits(24) == 48
    assert lc48.core_start == 6 and lc48.core_end == 18 and lc48.num_passes == 3
    assert lc48.loop_start == 6 and lc48.loop_end == 18 and lc48.num_loops == 3
    assert lc48.d_rel == 16 and lc48.rel_extent == 1024 and abs(lc48.qk_l2_clip - 22.6274) < 1e-3

    # 2) Build small-dimension full-feature Inkling-2-Mini (8 physical layers, core [2,6) x 3 = 16 visits).
    gen = torch.Generator().manual_seed(41)
    hidden, vocab = 64, 96
    n_heads, n_kv, head_dim = 4, 2, 16
    layers: list[nn.Module] = []
    for idx in range(8):
        is_core = 2 <= idx < 6
        attn = _TinyInklingAttn(
            hidden=hidden,
            num_heads=n_heads,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            d_rel=16,
            rel_extent=64,
            gen=gen,
        )
        moe = _SiTUMoE(hidden=hidden, inter=32, num_experts=4, top_k=2, gen=gen)
        br = _InklingBlockAttnRes(hidden=hidden, block_size=4, gen=gen) if (idx % 2 == 0) else None
        ctrl = _InklingCrossPassCtrl(hidden=hidden, gate_rank=16, gen=gen) if is_core else None
        layers.append(
            _TinyLayer(
                hidden,
                layer_type="full_attention",
                attn=attn,
                mlp=moe,
                block_attn_res=br,
                cross_pass_ctrl=ctrl,
            )
        )

    cfg = SimpleNamespace(
        model_type="inkling2_mini",
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=8,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        loop_config={
            "core_start": 2,
            "core_end": 6,
            "num_passes": 3,
            "gate_rank": 16,
            "block_size": 4,
            "d_rel": 16,
            "rel_extent": 64,
            "qk_l2_clip": 22.627416997969522,
            "no_rope": True,
            "use_dyn_conv4": True,
        },
    )
    model = _TinyCausalLM(vocab, hidden, layers, _RotaryEmb(head_dim), cfg, gen)
    assert is_hybrid_supported_model(model)

    prompt = torch.tensor([[3, 7, 11, 15, 19]], dtype=torch.long)
    p_len = int(prompt.shape[1])
    draft = [21, 25, 29, 33]

    # Sequential M=1 runner
    r_m1 = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    assert len(r_m1._exec_schedule) == 16
    assert len(r_m1._loop_kv_slot_map) == 16
    assert len(r_m1._dyn_conv4_k_rings) == 16
    assert r_m1.memory_stats()["num_logical_visits"] == 16

    r_m1.prefill(prompt)
    seq_logits = []
    for i, tok in enumerate(draft):
        lg = r_m1.decode_one(torch.tensor([[tok]]), pos=p_len + i)
        seq_logits.append(lg.clone())
    seq_stack = torch.stack(seq_logits, dim=1)
    seq_toks = torch.argmax(seq_stack[0], dim=-1).tolist()

    # Batch verify_tokens(M=4) runner
    r_v4 = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    r_v4.prefill(prompt)
    v4_logits = r_v4.verify_tokens(torch.tensor([draft]), start_pos=p_len)
    v4_toks = torch.argmax(v4_logits[0], dim=-1).tolist()

    assert v4_toks == seq_toks, f"Inkling M=1 vs verify(M=4) token mismatch: {v4_toks} vs {seq_toks}"
    max_diff = (seq_stack - v4_logits).abs().max().item()
    assert max_diff < 1e-4, f"Inkling M=1 vs verify(M=4) max_diff={max_diff:.3e}"

    # Verify crop() rollback restores KV slots + per-visit dyn_conv4 ring buffers cleanly.
    alt_tail = [41, 43]
    r_v4.crop(p_len + 2)
    rolled_logits = r_v4.verify_tokens(torch.tensor([alt_tail]), start_pos=p_len + 2)

    r_ref = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    r_ref.prefill(prompt)
    ref_tail = []
    for i, tok in enumerate(draft[:2] + alt_tail):
        lg = r_ref.decode_one(torch.tensor([[tok]]), pos=p_len + i)
        if i >= 2:
            ref_tail.append(lg.clone())
    ref_stack = torch.stack(ref_tail, dim=1)
    assert (rolled_logits - ref_stack).abs().max().item() < 1e-4
    assert torch.argmax(rolled_logits[0], dim=-1).tolist() == torch.argmax(ref_stack[0], dim=-1).tolist()


def test_qwen38_flash_next_hybrid_qsa_gr4_moe_engram_treewy_and_doorbell_bit_exact(
    tmp_path: Path,
) -> None:
    """Qwen3.8-Flash-Next (GDN + QSA HyTopK + HYPER_GR4 + TrellisMoE + NGQ2 PLE + TreeWY + 3-tier Doorbell)."""
    gen = torch.Generator().manual_seed(53)
    hidden, vocab = 128, 96
    pol = RoleQuantPolicy(routed_expert_bits=2, trellis_depth=8)

    moe0 = TrellisMoEBlock(
        hidden_dim=hidden, expert_dim=128, num_experts=8, top_k=2, shared_dim=64, policy=pol, seed=101
    )
    moe1 = TrellisMoEBlock(
        hidden_dim=hidden, expert_dim=128, num_experts=8, top_k=2, shared_dim=64, policy=pol, seed=202
    )
    assert moe0.routed_experts is not None and moe1.routed_experts is not None

    engram_proj = nn.Linear(128, hidden, bias=False)
    engram_gate = nn.Linear(hidden, 1, bias=False)
    with torch.no_grad():
        engram_proj.weight.normal_(0.0, 0.04, generator=gen)
        engram_gate.weight.normal_(0.0, 0.04, generator=gen)

    layer0 = _TinyLayer(
        hidden,
        layer_type="linear_attention",
        linear_attn=_TinyGDN(hidden, num_k_heads=2, num_v_heads=2, head_k_dim=64, head_v_dim=64, gen=gen),
        mlp=moe0,
        pre_attn_hyper=_GR4Hyper(hidden, rank=32, n_branches=4, gen=gen),
        post_attn_hyper=_GR4Hyper(hidden, rank=32, n_branches=4, gen=gen),
    )
    layer1 = _TinyLayer(
        hidden,
        layer_type="full_attention",
        attn=_TinySparseQSAAttn(
            hidden=hidden, num_heads=4, num_kv_heads=2, head_dim=64, h_idx_q=2, h_idx_k=1, d_idx=16, gen=gen
        ),
        mlp=moe1,
        pre_attn_hyper=_GR4Hyper(hidden, rank=32, n_branches=4, gen=gen),
        post_attn_hyper=_GR4Hyper(hidden, rank=32, n_branches=4, gen=gen),
        engram_proj=engram_proj,
        engram_gate=engram_gate,
    )

    cfg = SimpleNamespace(
        model_type="qwen3_8_flash_next",
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "full_attention"],
    )
    model = _TinyCausalLM(vocab, hidden, [layer0, layer1], _RotaryEmb(64), cfg, gen)
    assert is_hybrid_supported_model(model)

    engram_res = _make_engram_engine(row_dim=128, seed=71)
    engram_tree = _make_engram_engine(row_dim=128, seed=71)
    engram_off = _make_engram_engine(row_dim=128, seed=71)

    # Pack all 2 layers x 8 experts into experts.mate for 3-tier strictly-lossless Doorbell offload.
    mate_path = tmp_path / "qwen38_flash_next_experts.mate"
    with ExpertsMateWriter(mate_path, num_layers=2, num_experts_per_layer=8) as writer:
        writer.write_layers([list(moe0.routed_experts), list(moe1.routed_experts)])

    prompt = torch.tensor([[4, 9, 14, 19, 24, 29]], dtype=torch.long)
    p_len = int(prompt.shape[1])
    draft = [31, 35, 39, 43]

    try:
        r_res = HybridFastDecodeRunner(
            model,
            max_seq_len=64,
            kv_mode="r4kv",
            use_cuda_graph=False,
            engram_engine=engram_res,
            engram_layer_ids=[1],
            sparse_page_size=4,
            sparse_top_k_blocks=4,
            sparse_n_sink_blocks=1,
            sparse_n_local_blocks=1,
        )
        assert r_res.memory_stats()["hyper_num_branches"] == 4
        assert "sparse_qsa" in r_res.memory_stats()
        assert "engram" in r_res.memory_stats()

        # Verify M=1 sequential vs TreeWY verify_tokens(M=4) on Qwen3.8-Flash-Next.
        r_res.prefill(prompt)
        m1_logits = [r_res.decode_one(torch.tensor([[t]]), pos=p_len + i).clone() for i, t in enumerate(draft)]
        m1_stack = torch.stack(m1_logits, dim=1)

        r_tree = HybridFastDecodeRunner(
            model,
            max_seq_len=64,
            kv_mode="r4kv",
            use_cuda_graph=False,
            engram_engine=engram_tree,
            engram_layer_ids=[1],
            sparse_page_size=4,
            sparse_top_k_blocks=4,
            sparse_n_sink_blocks=1,
            sparse_n_local_blocks=1,
        )
        r_tree.prefill(prompt)
        v4_logits = r_tree.verify_tokens(torch.tensor([draft]), start_pos=p_len)
        assert (m1_stack - v4_logits).abs().max().item() < 1e-4

        # Verify 3-tier Doorbell offload matches resident with 0.000e+00 max abs diff!
        with ExpertsMateReader(mate_path) as reader:
            store = ThreeTierExpertStore(
                reader,
                total_vram_slots=6,
                ram_victim_slots=6,
                preload_initial_hot=True,
            )
            co_exec = FreeTokenCoExecutor(pcie_gbps=25.0, cpu_hrq_gbps=25.0, gpu_gbps=1000.0)
            offload_eng = DoorbellOffloadEngine(
                store,
                co_executor=co_exec,
                max_misses_per_layer=32,
                async_doorbell_worker=True,
                adaptive_q_star=False,
                promote_cold_on_miss=True,
            )
            try:
                r_off = HybridFastDecodeRunner(
                    model,
                    max_seq_len=64,
                    kv_mode="r4kv",
                    use_cuda_graph=False,
                    engram_engine=engram_off,
                    engram_layer_ids=[1],
                    offload_engine=offload_eng,
                    sparse_page_size=4,
                    sparse_top_k_blocks=4,
                    sparse_n_sink_blocks=1,
                    sparse_n_local_blocks=1,
                )
                l0_res = r_res.prefill(prompt)
                l0_off = r_off.prefill(prompt)
                assert float((l0_res - l0_off).abs().max().item()) == 0.0

                for i, tok in enumerate(draft):
                    d_res = r_res.decode_one(torch.tensor([[tok]]), pos=p_len + i)
                    d_off = r_off.decode_one(torch.tensor([[tok]]), pos=p_len + i)
                    diff = float((d_res - d_off).abs().max().item())
                    assert diff == 0.0, f"step {i}: Doorbell offload vs resident diff={diff:.3e}"

                gen_res = r_res.generate(prompt, max_new_tokens=6)
                gen_off = r_off.generate(prompt, max_new_tokens=6)
                assert gen_res["token_ids"] == gen_off["token_ids"]
                off_st = offload_eng.stats()
                assert (off_st["total_pcie_cold_routes"] + off_st["total_cpu_cold_routes"]) > 0
            finally:
                offload_eng.close()
    finally:
        engram_res.close()
        engram_tree.close()
        engram_off.close()


def test_hy4_flash_ihc4_mla_indexpool_latent_moe_engram_and_mega_mhc() -> None:
    """Hy4-Flash (HYPER_IHC4 + MLA IndexPool + LatentMoE + Engram) & DeepSeek-V4.1 HYPER_MEGA_MHC."""
    gen = torch.Generator().manual_seed(67)
    hidden, vocab = 64, 80
    engram_proj = nn.Linear(128, hidden, bias=False)
    engram_gate = nn.Linear(hidden, 1, bias=False)
    with torch.no_grad():
        engram_proj.weight.normal_(0.0, 0.04, generator=gen)
        engram_gate.weight.normal_(0.0, 0.04, generator=gen)

    l0 = _TinyLayer(
        hidden,
        layer_type="full_attention",
        attn=_TinyMLAAttn(hidden, num_heads=4, d_c=32, d_rope=16, csa2_mode="indexpool", gen=gen),
        mlp=_LatentMoE(hidden=hidden, latent_dim=32, inter=32, num_experts=6, top_k=2, gen=gen),
        pre_attn_hyper=_IHC4Hyper(hidden, n_branches=4, gen=gen),
        post_attn_hyper=_IHC4Hyper(hidden, n_branches=4, gen=gen),
    )
    l1 = _TinyLayer(
        hidden,
        layer_type="full_attention",
        attn=_TinyMLAAttn(hidden, num_heads=4, d_c=32, d_rope=16, csa2_mode="csa2", gen=gen),
        mlp=_LatentMoE(hidden=hidden, latent_dim=32, inter=32, num_experts=6, top_k=2, gen=gen),
        pre_attn_hyper=_MegaMHCHyper(hidden, n_branches=4, gen=gen),
        post_attn_hyper=_MegaMHCHyper(hidden, n_branches=4, gen=gen),
        engram_proj=engram_proj,
        engram_gate=engram_gate,
    )

    cfg = SimpleNamespace(
        model_type="hy4_flash",
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
    )
    model = _TinyCausalLM(vocab, hidden, [l0, l1], _RotaryEmb(16), cfg, gen)
    assert is_hybrid_supported_model(model)

    eng1 = _make_engram_engine(row_dim=128, seed=89)
    eng2 = _make_engram_engine(row_dim=128, seed=89)
    try:
        r_m1 = HybridFastDecodeRunner(
            model,
            max_seq_len=64,
            kv_mode="r4kv",
            use_cuda_graph=False,
            engram_engine=eng1,
            engram_layer_ids=[1],
            sparse_page_size=4,
            sparse_top_k_blocks=4,
        )
        assert "mla_fp4" in r_m1.memory_stats()
        assert r_m1.memory_stats()["hyper_num_branches"] == 4

        prompt = torch.tensor([[2, 5, 8, 11, 14]], dtype=torch.long)
        out = r_m1.generate(prompt, max_new_tokens=6)
        assert len(out["token_ids"]) == 6

        # Verify M=1 vs verify_tokens(M=4) parity on MLA IndexPool + HYPER_IHC4 + HYPER_MEGA_MHC + LatentMoE.
        p_len = int(prompt.shape[1])
        draft = [17, 20, 23, 26]
        r_m1.prefill(prompt)
        seq_lg = torch.stack(
            [r_m1.decode_one(torch.tensor([[t]]), pos=p_len + i).clone() for i, t in enumerate(draft)],
            dim=1,
        )

        r_v4 = HybridFastDecodeRunner(
            model,
            max_seq_len=64,
            kv_mode="r4kv",
            use_cuda_graph=False,
            engram_engine=eng2,
            engram_layer_ids=[1],
            sparse_page_size=4,
            sparse_top_k_blocks=4,
        )
        r_v4.prefill(prompt)
        v4_lg = r_v4.verify_tokens(torch.tensor([draft]), start_pos=p_len)
        assert (seq_lg - v4_lg).abs().max().item() < 1e-4
        assert torch.argmax(seq_lg[0], dim=-1).tolist() == torch.argmax(v4_lg[0], dim=-1).tolist()
    finally:
        eng1.close()
        eng2.close()


def test_qwen38_27b_treewy_h2fp8_multiq_r4kv_and_screened_lm_head_parity() -> None:
    """Qwen3.8-27B TreeWY GDN + H2-FP8 auto-selection + MultiQ R4KV + Screened LM-Head greedy parity."""
    gen = torch.Generator().manual_seed(79)
    hidden, vocab = 128, 160
    l0 = _TinyLayer(
        hidden,
        layer_type="linear_attention",
        linear_attn=_TinyGDN(hidden, num_k_heads=2, num_v_heads=2, head_k_dim=64, head_v_dim=64, gen=gen),
        mlp=_SimpleSwiGLUMLP(hidden, 128, gen),
    )
    l1 = _TinyLayer(
        hidden,
        layer_type="full_attention",
        attn=_TinyFullAttn(hidden, num_heads=2, num_kv_heads=2, head_dim=64, gen=gen),
        mlp=_SimpleSwiGLUMLP(hidden, 128, gen),
    )
    cfg = SimpleNamespace(
        model_type="qwen3_8_27b",
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "full_attention"],
    )
    model = _TinyCausalLM(
        vocab, hidden, [l0, l1], _RotaryEmb(64), cfg, gen, trellis_lm_head=True
    )
    assert is_hybrid_supported_model(model)

    # 1) Verify automatic GDN state precision selection: B < 16 vs B >= 16.
    r_b1 = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="r4kv", use_cuda_graph=False, max_batch_size=1
    )
    assert r_b1.gdn_state_fp8 is False
    assert r_b1._gdn_state_mode == GDN_STATE_FP32

    r_b16 = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="r4kv", use_cuda_graph=False, max_batch_size=16
    )
    assert r_b16.gdn_state_fp8 is True
    assert r_b16._gdn_state_mode == GDN_STATE_H2_FP8

    prompt = torch.tensor([[6, 12, 18, 24, 30]], dtype=torch.long)
    p_len = int(prompt.shape[1])
    draft = [36, 42, 48, 54]

    # 2a) Verify TreeWY GDN + MultiQ Tree-Mask R4KV in FP32 mode: M=1 vs chain & branching tree (< 1e-4).
    r_fp32_m1 = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="r4kv", use_cuda_graph=False, gdn_state_fp8=False
    )
    r_fp32_m1.prefill(prompt)
    seq_fp32 = torch.stack(
        [r_fp32_m1.decode_one(torch.tensor([[t]]), pos=p_len + i).clone() for i, t in enumerate(draft)],
        dim=1,
    )
    r_fp32_v4 = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="r4kv", use_cuda_graph=False, gdn_state_fp8=False
    )
    r_fp32_v4.prefill(prompt)
    v4_fp32 = r_fp32_v4.verify_tokens(torch.tensor([draft]), start_pos=p_len)
    assert (seq_fp32 - v4_fp32).abs().max().item() < 1e-4

    # 2b) Verify TreeWY GDN + MultiQ Tree-Mask R4KV in H2-FP8 mode:
    #     - Token 0 matches decode_one(gdn_decode_step_h2fp8) identically (< 1e-4) from same H2-FP8 ckpt.
    #     - Branching tree path [0, 3, 4] matches independent chain verify_tokens([36, 60, 66]) to < 1e-4.
    r_fp8_m1 = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="r4kv", use_cuda_graph=False, gdn_state_fp8=True
    )
    r_fp8_m1.prefill(prompt)
    tok0_fp8_m1 = r_fp8_m1.decode_one(torch.tensor([[draft[0]]]), pos=p_len).clone()

    r_fp8_v4 = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="r4kv", use_cuda_graph=False, gdn_state_fp8=True
    )
    r_fp8_v4.prefill(prompt)
    v4_fp8 = r_fp8_v4.verify_tokens(torch.tensor([draft]), start_pos=p_len)
    assert (tok0_fp8_m1 - v4_fp8[:, 0, :]).abs().max().item() < 1e-4

    tree_toks = [36, 42, 48, 60, 66]
    ancestor_bits = torch.tensor([0b00001, 0b00011, 0b00111, 0b01001, 0b11001], dtype=torch.int32)
    r_tree = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="r4kv", use_cuda_graph=False, gdn_state_fp8=True
    )
    r_tree.prefill(prompt)
    tree_lg = r_tree.verify_tokens(
        torch.tensor([tree_toks]), start_pos=p_len, ancestor_mask=ancestor_bits
    )
    r_branch_b = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="r4kv", use_cuda_graph=False, gdn_state_fp8=True
    )
    r_branch_b.prefill(prompt)
    b_lg = r_branch_b.verify_tokens(torch.tensor([[36, 60, 66]]), start_pos=p_len)
    assert (tree_lg[:, [0, 3, 4], :] - b_lg).abs().max().item() < 1e-4

    # 3) Verify Bit-Exact Cauchy-Schwarz Screened LM-Head greedy parity against unscreened DP4A exact argmax.
    r_screen = HybridFastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="r4kv",
        use_cuda_graph=False,
        gdn_state_fp8=True,
        use_screened_head=True,
    )
    assert r_screen._screened_head_index is not None
    gen_screen = r_screen.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert gen_screen["screened_head_active"] is True
    assert len(gen_screen["token_ids"]) == 6

    # Compare every decode step's screened argmax against exact full-vocab DP4A top-1 via screened_head_topk_i8.
    r_ref = HybridFastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="r4kv",
        use_cuda_graph=False,
        gdn_state_fp8=True,
        use_screened_head=False,
    )
    first_lg = r_ref.prefill(prompt)
    cur_tok = int(torch.argmax(first_lg[0], dim=-1).item())
    assert cur_tok == gen_screen["token_ids"][0]

    lm_lin = model.lm_head
    assert isinstance(lm_lin, TrellisLinear)
    idx_meta = r_screen._screened_head_index
    for step_i in range(1, 6):
        # Run reference step and capture pre-head hidden state via direct hook.
        captured_h: list[torch.Tensor] = []
        handle = model.model.norm.register_forward_hook(
            lambda _m, _inp, out: captured_h.append(out.detach().clone())
        )
        try:
            _ = r_ref.decode_one(torch.tensor([[cur_tok]]), pos=p_len + step_i - 1)
        finally:
            handle.remove()
        h_norm = captured_h[0].reshape(1, -1)
        x_i8, x_sc = _fwht_quantize_i8_cpu(
            h_norm, lm_lin.signs_in, lm_lin.padded_in, lm_lin.subspace_dim
        )
        _, top1_idx, _ = screened_head_topk_i8(
            x_i8,
            x_sc,
            lm_lin.packed,
            lm_lin.tile_scales,
            lm_lin.lut_f32,
            idx_meta["coarse_packed"],
            idx_meta["coarse_scales"],
            idx_meta["err_norms"],
            lm_lin.out_features,
            lm_lin.padded_in,
            lm_lin.bits,
            lm_lin.trellis_depth,
            lm_lin.a0,
            lm_lin.a1,
            k=1,
            subspace_dim=lm_lin.subspace_dim,
            coarse_bits=int(idx_meta["coarse_bits"]),
        )
        cur_tok = int(top1_idx[0, 0].item())
        assert cur_tok == gen_screen["token_ids"][step_i]
