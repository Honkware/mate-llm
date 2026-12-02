"""Neural chat drafters (HF DFlash, HF EAGLE-3, and small sibling LMs) plus unified loader.

Implements bit-accurate inference for HuggingFace DFlash block-diffusion drafters,
EAGLE-3 autoregressive feature drafters, and quantized sibling FastDecodeRunner
drafters with O(1) KV rollback and lossless draft distributions.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ._policy import RoleQuantPolicy
from ._sampling import _logits_to_probs, _sample_from_probs
from .cuda_ext._ops_spec import (
    DFLASH_ATTN_SPLITS,
    INT4_EPI_TOPK16,
    choose_int4_group_size,
    dflash2_candidate_selector,
    dflash2_grouped_dynamic_conv,
    dflash_gqa_attn,
    dflash_rope_kv_append,
    gather_layer_taps,
    has_dflash_int4_ops,
    has_rmsnorm_op,
    int4_gemm,
    int4_rescore_topk,
    pack_int4_half_split,
    rmsnorm,
    unpack_int4_half_split,
)
from .fast_decode import FastDecodeRunner
from .hf import quantize_model
from .speculative import (
    Int4MtpLinear,
    NativeMTPDrafter,
    SpeculativeTree,
    UnifiedSpeculatorRouter,
    UnifiedSpeculatorRouterConfig,
    _DraftDistribution,
    _build_tree_ancestor_masks,
    get_int4_scratch_workspace,
)


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """Select target layer indices evenly across [1, num_target_layers - 3] for DFlash."""
    if num_draft_layers <= 0 or num_target_layers <= 0:
        return []
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start = 1 if num_target_layers > 2 else 0
    end = max(start, num_target_layers - 3)
    if end <= start:
        return [min(num_target_layers - 1, max(0, i)) for i in range(num_draft_layers)]
    span = end - start
    return [
        round(start + (i * span) / float(num_draft_layers - 1))
        for i in range(num_draft_layers)
    ]


def default_eagle3_target_layer_ids(num_target_layers: int) -> tuple[int, int, int]:
    """Return 0-based post-layer tap indices matching HF/vLLM EAGLE-3 (2, N//2, N-3)."""
    n = int(num_target_layers)
    if n >= 7:
        raw = (1, n // 2 - 1, n - 4)
        clamped = tuple(sorted(min(n - 1, max(0, idx)) for idx in raw))
        return (clamped[0], clamped[1], clamped[2])
    if n >= 3:
        return (0, n // 2, n - 1)
    if n == 2:
        return (0, 0, 1)
    return (0, 0, 0)


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, weight_offset: float = 0.0) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))
        self.eps = float(eps)
        self.weight_offset = float(weight_offset)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if w.device != x.device:
            w = w.to(device=x.device)
        if (x.is_cuda and has_rmsnorm_op()) or self.weight_offset != 0.0:
            return rmsnorm(x, w, self.eps, weight_offset=self.weight_offset)
        if w.dtype != x.dtype:
            w = w.to(dtype=x.dtype)
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.hidden_size,), w, self.eps)
        xf = x.to(torch.float32)
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(dtype=x.dtype) * w


def _resolve_draft_head_svd_rank(vocab_size: int, hidden_size: int) -> int:
    """Resolve SVD screening rank from MATE_DRAFT_HEAD_SVD_RANK (opt-in; default 0 for lossless full-K INT4)."""
    raw = os.environ.get("MATE_DRAFT_HEAD_SVD_RANK", "0").strip()
    if raw in ("", "0", "false", "False", "off", "OFF", "none", "None"):
        return 0
    try:
        req = int(raw)
    except ValueError:
        req = 0
    if req <= 0:
        return 0
    v = int(vocab_size)
    k = int(hidden_size)
    if v < 65536 or k < 2048:
        return 0
    max_rank = max(32, min(1024, (k // 2 // 32) * 32))
    aligned = ((req + 31) // 32) * 32
    return max(32, min(aligned, max_rank))


def _resolve_draft_head_screen_k(vocab_size: int) -> int:
    """Resolve stage-1 screening candidate count C_screen from MATE_DRAFT_HEAD_SCREEN_K (default 128)."""
    raw = os.environ.get("MATE_DRAFT_HEAD_SCREEN_K", "128").strip()
    try:
        req = int(raw)
    except ValueError:
        req = 128
    return max(16, min(256, req, int(vocab_size)))


def _resolve_draft_core_vocab_size(vocab_size: int) -> int:
    """Resolve core-vocab row count for draft INT4 lm_head pruning from MATE_DRAFT_CORE_VOCAB.

    Defaults to 98304 when vocab_size > 110000 and 0 (disabled) otherwise.
    Set MATE_DRAFT_CORE_VOCAB=0 to disable pruning completely.
    """
    v = int(vocab_size)
    if v <= 0:
        return 0
    raw = os.environ.get("MATE_DRAFT_CORE_VOCAB")
    if raw is None or raw.strip() == "":
        return 98304 if v > 110000 else 0
    norm = raw.strip()
    if norm in ("0", "false", "False", "off", "OFF", "none", "None"):
        return 0
    try:
        req = int(norm)
    except ValueError:
        return 98304 if v > 110000 else 0
    if req <= 0 or req >= v:
        return 0
    return req


def _collect_special_token_ids(
    target_runner: Any = None,
    config: Any = None,
    tokenizer: Any = None,
) -> tuple[int, ...]:
    """Collect valid special/EOS/BOS/PAD/mask token IDs from tokenizer and model configs."""
    ids: set[int] = set()

    def _add_val(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, int):
            if val >= 0:
                ids.add(int(val))
            return
        if isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                    ids.add(int(item))

    sources: list[Any] = []
    if tokenizer is not None:
        sources.append(tokenizer)
    if target_runner is not None:
        tok = getattr(target_runner, "tokenizer", None)
        if tok is not None:
            sources.append(tok)
        model = getattr(target_runner, "model", None)
        if model is not None:
            m_cfg = getattr(model, "config", None)
            if m_cfg is not None:
                sources.append(m_cfg)
                t_cfg = getattr(m_cfg, "text_config", None)
                if t_cfg is not None and t_cfg is not m_cfg:
                    sources.append(t_cfg)
            g_cfg = getattr(model, "generation_config", None)
            if g_cfg is not None:
                sources.append(g_cfg)
    if config is not None:
        sources.append(config)

    for src in sources:
        for attr in ("eos_token_id", "bos_token_id", "pad_token_id", "mask_token_id", "all_special_ids"):
            _add_val(getattr(src, attr, None))

    return tuple(sorted(ids))


def _install_int4_core_vocab_support() -> None:
    """Attach d2t remapping and lossless core-vocab row pruning onto Int4MtpLinear."""
    if getattr(Int4MtpLinear, "_mate_core_vocab_installed", False):
        return

    orig_init = Int4MtpLinear.__init__
    orig_forward_argmax = Int4MtpLinear.forward_argmax
    orig_to = Int4MtpLinear.to

    def _init_with_d2t(
        self: Int4MtpLinear,
        qweight: torch.Tensor,
        qscale: torch.Tensor,
        in_features: int,
        out_features: int,
        bias: torch.Tensor | None = None,
        *,
        group_size: int | None = None,
        out_dtype: torch.dtype | None = None,
        d2t: torch.Tensor | None = None,
    ) -> None:
        orig_init(
            self,
            qweight,
            qscale,
            in_features,
            out_features,
            bias,
            group_size=group_size,
            out_dtype=out_dtype,
        )
        d2t_buf = None if d2t is None else d2t.detach().to(device=self.qweight.device, dtype=torch.int64).contiguous()
        self.register_buffer("d2t", d2t_buf)

    def _forward_argmax_with_d2t(
        self: Int4MtpLinear,
        x: torch.Tensor,
        *,
        valid_vocab_size: int | None = None,
        softcap: float | None = None,
        d2t: torch.Tensor | None = None,
        out_tok: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eff_d2t = d2t if d2t is not None else getattr(self, "d2t", None)
        return orig_forward_argmax(
            self,
            x,
            valid_vocab_size=valid_vocab_size,
            softcap=softcap,
            d2t=eff_d2t,
            out_tok=out_tok,
        )

    def _forward_topk_with_d2t(
        self: Int4MtpLinear,
        x: torch.Tensor,
        k: int = 16,
        *,
        valid_vocab_size: int | None = None,
        softcap: float | None = None,
        d2t: torch.Tensor | None = None,
        out_vals: torch.Tensor | None = None,
        out_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eff_d2t = d2t if d2t is not None else getattr(self, "d2t", None)
        x_2d = x.reshape(-1, self.in_features)
        m = int(x_2d.shape[0])
        tk = int(k)
        cap = float(softcap) if (softcap is not None and softcap > 0.0) else 0.0
        eff_v = int(valid_vocab_size) if (valid_vocab_size is not None and valid_vocab_size > 0) else 0

        if (
            x_2d.is_cuda
            and self.qweight.is_cuda
            and m <= 16
            and 1 <= tk <= 16
            and has_dflash_int4_ops()
        ):
            ws = get_int4_scratch_workspace(x_2d.device)
            x_q8, x_sc, x_s8, c_vals, c_idx = ws.get_buffers(
                m, self.k_pad, self.group_size, self.out_features, INT4_EPI_TOPK16
            )
            tv = (
                out_vals
                if out_vals is not None
                else torch.empty((m, tk), dtype=torch.float32, device=x_2d.device)
            )
            ti = (
                out_idx
                if out_idx is not None
                else torch.empty((m, tk), dtype=torch.int64, device=x_2d.device)
            )
            int4_gemm(
                x_2d,
                self.qweight,
                self.qscale,
                self.group_size,
                bias=self.bias,
                softcap=cap,
                epilogue_mode=INT4_EPI_TOPK16,
                valid_vocab_size=eff_v,
                top_k=tk,
                x_q8_u32=x_q8,
                x_scale=x_sc,
                x_sum8=x_s8,
                cta_vals=c_vals,
                cta_idx=c_idx,
                out_vals=tv,
                out_idx=ti,
                d2t=eff_d2t,
            )
            return tv, ti

        logits = self.forward(x_2d, softcap=softcap).to(torch.float32)
        lim = eff_v if (0 < eff_v < self.out_features) else self.out_features
        k_avail = min(tk, lim)
        vals, idx = torch.topk(logits[:, :lim], k_avail, dim=-1, largest=True, sorted=True)
        idx = idx.to(dtype=torch.int64)
        if eff_d2t is not None and eff_d2t.numel() >= self.out_features:
            idx = idx + eff_d2t.to(device=idx.device, dtype=torch.int64)[idx]
        if k_avail < tk:
            vals = torch.cat(
                (vals, torch.full((m, tk - k_avail), float("-inf"), dtype=torch.float32, device=x_2d.device)),
                dim=-1,
            )
            idx = torch.cat(
                (idx, torch.zeros((m, tk - k_avail), dtype=torch.int64, device=x_2d.device)),
                dim=-1,
            )
        if out_vals is not None:
            out_vals.view(-1)[: m * tk].view(m, tk).copy_(vals)
            vals = out_vals
        if out_idx is not None:
            out_idx.view(-1)[: m * tk].view(m, tk).copy_(idx.to(dtype=out_idx.dtype))
            idx = out_idx
        return vals, idx

    @torch.no_grad()
    def _prune_core_vocab(
        self: Int4MtpLinear,
        core_vocab_size: int,
        extra_token_ids: Sequence[int] = (),
        *,
        max_vocab_size: int | None = None,
    ) -> Int4MtpLinear:
        """Create a row-pruned Int4MtpLinear keeping V_core prefix + extra_token_ids.

        Preserves ``pruned.full_q4 = self`` so target verification can always unwrap
        to the exact full vocabulary. Uses a zero-copy slice when ``keep_ids == arange(V_core)``.
        """
        eff_full_v = (
            min(int(self.out_features), int(max_vocab_size))
            if (max_vocab_size is not None and int(max_vocab_size) > 0)
            else int(self.out_features)
        )
        v_core = int(core_vocab_size)
        if v_core <= 0 or v_core >= eff_full_v:
            return self

        extras_sorted = sorted(
            {int(tid) for tid in extra_token_ids if 0 <= int(tid) < eff_full_v}
        )
        if len(extras_sorted) >= v_core:
            keep_list = extras_sorted[:v_core]
            is_identity = keep_list == list(range(v_core))
        else:
            prefix_len = v_core
            while True:
                hi_ids = [tid for tid in extras_sorted if tid >= prefix_len]
                new_prefix_len = v_core - len(hi_ids)
                if new_prefix_len == prefix_len:
                    break
                prefix_len = new_prefix_len
            keep_list = list(range(prefix_len)) + hi_ids
            is_identity = len(hi_ids) == 0

        dev = self.qweight.device
        if is_identity:
            qw_pruned = self.qweight[:v_core]
            qs_pruned = self.qscale[:v_core]
            b_pruned = None if self.bias is None else self.bias[:v_core]
            d2t_t: torch.Tensor | None = None
        else:
            keep_t = torch.tensor(keep_list, dtype=torch.int64, device=dev)
            qw_pruned = self.qweight.index_select(0, keep_t).contiguous()
            qs_pruned = self.qscale.index_select(0, keep_t).contiguous()
            b_pruned = (
                None
                if self.bias is None
                else self.bias.index_select(0, keep_t.to(device=self.bias.device)).contiguous()
            )
            d2t_t = (keep_t - torch.arange(v_core, dtype=torch.int64, device=dev)).contiguous()

        pruned = Int4MtpLinear(
            qweight=qw_pruned,
            qscale=qs_pruned,
            in_features=self.in_features,
            out_features=v_core,
            bias=b_pruned,
            group_size=self.group_size,
            out_dtype=self.dtype,
            d2t=d2t_t,  # type: ignore[call-arg]
        )
        pruned.full_q4 = self  # type: ignore[attr-defined]
        return pruned

    @classmethod
    @torch.no_grad()
    def _from_weight_core_vocab(
        cls: type[Int4MtpLinear],
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        group_size: int = 128,
        core_vocab_size: int = 0,
        extra_token_ids: Sequence[int] = (),
        max_vocab_size: int | None = None,
    ) -> Int4MtpLinear:
        full_q4 = cls.from_weight(weight, bias, group_size=group_size)
        if int(core_vocab_size) > 0:
            return full_q4.prune_core_vocab(  # type: ignore[attr-defined]
                int(core_vocab_size),
                extra_token_ids=extra_token_ids,
                max_vocab_size=max_vocab_size,
            )
        return full_q4

    def _to_with_d2t_and_full(self: Int4MtpLinear, *args: Any, **kwargs: Any) -> Int4MtpLinear:
        moved = orig_to(self, *args, **kwargs)
        target_dev = moved.qweight.device
        cur_d2t = getattr(moved, "d2t", None)
        if isinstance(cur_d2t, torch.Tensor) and cur_d2t.device != target_dev:
            new_d2t = cur_d2t.to(device=target_dev)
            if "d2t" in moved._buffers:
                moved._buffers["d2t"] = new_d2t
            else:
                moved.d2t = new_d2t  # type: ignore[attr-defined]
        full_q4 = getattr(moved, "full_q4", None)
        if isinstance(full_q4, nn.Module) and full_q4 is not moved:
            fq_w = getattr(full_q4, "qweight", None)
            if isinstance(fq_w, torch.Tensor) and fq_w.device != target_dev:
                full_q4.to(device=target_dev)
        return moved

    Int4MtpLinear.__init__ = _init_with_d2t  # type: ignore[method-assign]
    Int4MtpLinear.forward_argmax = _forward_argmax_with_d2t  # type: ignore[method-assign]
    Int4MtpLinear.forward_topk = _forward_topk_with_d2t  # type: ignore[method-assign]
    Int4MtpLinear.prune_core_vocab = _prune_core_vocab  # type: ignore[attr-defined]
    Int4MtpLinear.from_weight_core_vocab = _from_weight_core_vocab  # type: ignore[attr-defined]
    Int4MtpLinear.to = _to_with_d2t_and_full  # type: ignore[method-assign]
    Int4MtpLinear._mate_core_vocab_installed = True  # type: ignore[attr-defined]


_install_int4_core_vocab_support()


@torch.no_grad()
def _compute_chunked_svd_basis(
    *,
    vocab_size: int,
    in_features: int,
    rank: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    row_chunk_fn: Any,
    chunk_rows: int = 8192,
    power_iters: int = 2,
    oversample: int = 32,
) -> torch.Tensor:
    """Compute top-R right singular basis V_basis [K, R] via low-VRAM chunked subspace iteration.

    Peak scratch memory stays under ~100 MB even for V=248K, K=5120 because only
    [chunk_rows, R_over] and [K, R_over] tensors are ever materialized.
    """
    k = int(in_features)
    v = int(vocab_size)
    r = max(1, min(int(rank), k, v))
    r_over = min(k, v, r + max(0, int(oversample)))
    step = max(1, int(chunk_rows))
    mm_dtype = compute_dtype if (device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16, torch.float32)) else torch.float32

    gen = torch.Generator(device="cpu")
    gen.manual_seed(0x4D415445)
    q = torch.randn((k, r_over), generator=gen, dtype=torch.float32).to(device=device)
    q, _ = torch.linalg.qr(q, mode="reduced")

    for _ in range(max(1, int(power_iters))):
        z = torch.zeros((k, r_over), dtype=torch.float32, device=device)
        q_mm = q.to(dtype=mm_dtype)
        for r0 in range(0, v, step):
            r1 = min(r0 + step, v)
            w_c = row_chunk_fn(r0, r1, mm_dtype)
            y_c = torch.mm(w_c, q_mm)
            z.add_(torch.mm(w_c.t(), y_c).to(dtype=torch.float32))
            del w_c, y_c
        del q_mm
        q, _ = torch.linalg.qr(z, mode="reduced")
        del z

    gram = torch.zeros((r_over, r_over), dtype=torch.float32, device=device)
    q_mm = q.to(dtype=mm_dtype)
    for r0 in range(0, v, step):
        r1 = min(r0 + step, v)
        w_c = row_chunk_fn(r0, r1, mm_dtype)
        y_c = torch.mm(w_c, q_mm).to(dtype=torch.float32)
        gram.add_(torch.mm(y_c.t(), y_c))
        del w_c, y_c
    del q_mm

    _, eigvecs = torch.linalg.eigh(gram)
    top_vecs = eigvecs[:, -r:].flip(-1).contiguous()
    v_basis = torch.mm(q, top_vecs).contiguous()
    del q, gram, eigvecs, top_vecs
    return v_basis


@torch.no_grad()
def _pack_projected_screen_q4(
    *,
    vocab_size: int,
    rank: int,
    v_basis: torch.Tensor,
    bias: torch.Tensor | None,
    device: torch.device,
    out_dtype: torch.dtype,
    row_chunk_fn: Any,
    screen_group_size: int = 64,
    chunk_rows: int = 8192,
) -> Int4MtpLinear:
    """Project W @ V_basis in row chunks and pack directly into a compact Int4MtpLinear."""
    v = int(vocab_size)
    r = int(rank)
    eff_g = choose_int4_group_size(r, screen_group_size)
    r_pad = max(32, ((r + 31) // 32) * 32)
    scale_dtype = torch.float16 if out_dtype == torch.float16 else torch.bfloat16
    mm_dtype = out_dtype if (device.type == "cuda" and out_dtype in (torch.bfloat16, torch.float16, torch.float32)) else torch.float32
    vb_mm = v_basis.to(device=device, dtype=mm_dtype).contiguous()

    qw = torch.empty((v, r_pad // 2), dtype=torch.uint8, device=device)
    qs = torch.empty((v, r_pad // eff_g), dtype=scale_dtype, device=device)
    step = max(1, int(chunk_rows))
    for r0 in range(0, v, step):
        r1 = min(r0 + step, v)
        w_c = row_chunk_fn(r0, r1, mm_dtype)
        w_low_c = torch.mm(w_c, vb_mm).to(dtype=out_dtype)
        qw_c, qs_c, _ = pack_int4_half_split(w_low_c, group_size=eff_g, chunk_rows=r1 - r0)
        qw[r0:r1].copy_(qw_c)
        qs[r0:r1].copy_(qs_c)
        del w_c, w_low_c, qw_c, qs_c
    del vb_mm

    b_dev = None if bias is None else (bias if bias.device == device else bias.to(device=device))
    return Int4MtpLinear(
        qweight=qw,
        qscale=qs,
        in_features=r,
        out_features=v,
        bias=b_dev,
        group_size=eff_g,
        out_dtype=out_dtype,
    )


class ScreenedInt4DraftHead(nn.Module):
    """Model-agnostic two-stage SVD low-rank screened INT4 draft head (CUDA-Graph safe).

    Stage 1 projects hidden states into the top-R right singular subspace of the lm_head
    and screens the full vocabulary in compact INT4 (e.g. 13x-20x smaller bandwidth) to
    produce C_screen candidates per token position.
    Stage 2 rescores those C_screen candidates with the exact full-K INT4 weights via
    ``mate_cuda_int4_rescore_topk`` and emits the exact sorted Top-K.
    """

    def __init__(
        self,
        full_q4: Int4MtpLinear,
        screen_q4: Int4MtpLinear,
        v_basis: torch.Tensor,
        *,
        screen_k: int = 128,
    ) -> None:
        super().__init__()
        self.full_q4 = full_q4
        self.screen_q4 = screen_q4
        self.in_features = int(full_q4.in_features)
        self.out_features = int(full_q4.out_features)
        self.svd_rank = int(v_basis.shape[1])
        self.screen_k = max(16, min(256, int(screen_k), self.out_features))
        self.register_buffer("v_basis", v_basis.detach().to(dtype=full_q4.dtype).contiguous())
        self._scratch_dev: torch.device | None = None
        self._scratch_dtype: torch.dtype | None = None
        self._h_low_buf: torch.Tensor | None = None
        self._screen_vals_buf: torch.Tensor | None = None
        self._screen_idx_buf: torch.Tensor | None = None
        self._rescore_scores_buf: torch.Tensor | None = None
        self._rescore_ids_buf: torch.Tensor | None = None
        self._argmax_val_buf: torch.Tensor | None = None
        self._argmax_idx_buf: torch.Tensor | None = None
        self._ensure_scratch(full_q4.qweight.device, full_q4.dtype)

    @property
    def qweight(self) -> torch.Tensor:
        return self.full_q4.qweight

    @property
    def qscales(self) -> torch.Tensor:
        return self.full_q4.qscales

    @property
    def bias(self) -> torch.Tensor | None:
        return self.full_q4.bias

    @property
    def k_pad(self) -> int:
        return int(self.full_q4.k_pad)

    @property
    def group_size(self) -> int:
        return int(self.full_q4.group_size)

    @property
    def dtype(self) -> torch.dtype:
        return self.full_q4.dtype

    def ensure_workspace(self, m_rows: int) -> None:
        from .cuda_ext._ops_spec import INT4_EPI_TOPK16
        from .speculative import get_int4_scratch_workspace

        dev = self.full_q4.qweight.device
        self._ensure_scratch(dev, self.full_q4.dtype)
        ws = get_int4_scratch_workspace(dev)
        ws.ensure(
            m_rows,
            self.screen_q4.k_pad,
            self.screen_q4.group_size,
            self.screen_q4.out_features,
            INT4_EPI_TOPK16,
        )
        ws.ensure(
            m_rows,
            self.full_q4.k_pad,
            self.full_q4.group_size,
            self.full_q4.out_features,
            INT4_EPI_TOPK16,
        )

    def _ensure_scratch(self, device: torch.device, dtype: torch.dtype) -> None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        if (
            self._scratch_dev == device
            and self._scratch_dtype == dtype
            and self._h_low_buf is not None
            and self._screen_idx_buf is not None
        ):
            return
        c_cap = self.screen_k
        self._scratch_dev = device
        self._scratch_dtype = dtype
        self._h_low_buf = torch.empty((16, self.svd_rank), dtype=dtype, device=device)
        self._screen_vals_buf = torch.empty((16, c_cap), dtype=torch.float32, device=device)
        self._screen_idx_buf = torch.empty((16, c_cap), dtype=torch.int64, device=device)
        self._rescore_scores_buf = torch.empty((16, c_cap), dtype=torch.float32, device=device)
        self._rescore_ids_buf = torch.empty((16, c_cap), dtype=torch.int64, device=device)
        self._argmax_val_buf = torch.empty((16, 1), dtype=torch.float32, device=device)
        self._argmax_idx_buf = torch.empty((16, 1), dtype=torch.int64, device=device)

    @classmethod
    @torch.no_grad()
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        group_size: int = 128,
        svd_rank: int = 384,
        screen_k: int = 128,
        screen_group_size: int = 64,
        chunk_rows: int = 8192,
        power_iters: int = 2,
    ) -> ScreenedInt4DraftHead:
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D [V, K], got shape {tuple(weight.shape)}")
        v, k = int(weight.shape[0]), int(weight.shape[1])
        dev = weight.device
        out_dtype = weight.dtype if weight.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        r = max(32, min(((int(svd_rank) + 31) // 32) * 32, k))

        def _dense_chunk(r0: int, r1: int, mm_dtype: torch.dtype) -> torch.Tensor:
            w_slice = weight[r0:r1]
            if w_slice.device != dev or w_slice.dtype != mm_dtype:
                return w_slice.to(device=dev, dtype=mm_dtype)
            return w_slice

        v_basis = _compute_chunked_svd_basis(
            vocab_size=v,
            in_features=k,
            rank=r,
            device=dev,
            compute_dtype=out_dtype,
            row_chunk_fn=_dense_chunk,
            chunk_rows=chunk_rows,
            power_iters=power_iters,
        )
        screen_q4 = _pack_projected_screen_q4(
            vocab_size=v,
            rank=int(v_basis.shape[1]),
            v_basis=v_basis,
            bias=bias,
            device=dev,
            out_dtype=out_dtype,
            row_chunk_fn=_dense_chunk,
            screen_group_size=screen_group_size,
            chunk_rows=chunk_rows,
        )
        full_q4 = Int4MtpLinear.from_weight(weight, bias, group_size=group_size)
        return cls(full_q4, screen_q4, v_basis, screen_k=screen_k)

    @classmethod
    @torch.no_grad()
    def from_int4_linear(
        cls,
        full_q4: Int4MtpLinear,
        *,
        svd_rank: int = 384,
        screen_k: int = 128,
        screen_group_size: int = 64,
        chunk_rows: int = 8192,
        power_iters: int = 2,
    ) -> ScreenedInt4DraftHead:
        v = int(full_q4.out_features)
        k = int(full_q4.in_features)
        dev = full_q4.qweight.device
        out_dtype = full_q4.dtype if full_q4.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        r = max(32, min(((int(svd_rank) + 31) // 32) * 32, k))

        def _q4_chunk(r0: int, r1: int, mm_dtype: torch.dtype) -> torch.Tensor:
            return unpack_int4_half_split(
                full_q4.qweight[r0:r1],
                full_q4.qscale[r0:r1],
                k,
                full_q4.group_size,
                dtype=mm_dtype,
            )

        v_basis = _compute_chunked_svd_basis(
            vocab_size=v,
            in_features=k,
            rank=r,
            device=dev,
            compute_dtype=out_dtype,
            row_chunk_fn=_q4_chunk,
            chunk_rows=chunk_rows,
            power_iters=power_iters,
        )
        screen_q4 = _pack_projected_screen_q4(
            vocab_size=v,
            rank=int(v_basis.shape[1]),
            v_basis=v_basis,
            bias=full_q4.bias,
            device=dev,
            out_dtype=out_dtype,
            row_chunk_fn=_q4_chunk,
            screen_group_size=screen_group_size,
            chunk_rows=chunk_rows,
        )
        return cls(full_q4, screen_q4, v_basis, screen_k=screen_k)

    def forward(
        self,
        x: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        softcap: float | None = None,
    ) -> torch.Tensor:
        return self.full_q4.forward(x, out=out, softcap=softcap)

    def forward_topk(
        self,
        x: torch.Tensor,
        k: int = 16,
        *,
        valid_vocab_size: int | None = None,
        softcap: float | None = None,
        out_vals: torch.Tensor | None = None,
        out_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d = x.reshape(-1, self.in_features)
        m = int(x_2d.shape[0])
        tk = int(k)
        if m == 0 or m > 16 or not (1 <= tk <= 16):
            return self.full_q4.forward_topk(
                x,
                k=tk,
                valid_vocab_size=valid_vocab_size,
                softcap=softcap,
                out_vals=out_vals,
                out_idx=out_idx,
            )

        dev = x_2d.device
        self._ensure_scratch(dev, x_2d.dtype)
        assert self._h_low_buf is not None
        assert self._screen_vals_buf is not None
        assert self._screen_idx_buf is not None
        assert self._rescore_scores_buf is not None
        assert self._rescore_ids_buf is not None

        cap = float(softcap) if (softcap is not None and softcap > 0.0) else 0.0
        eff_v = int(valid_vocab_size) if (valid_vocab_size is not None and valid_vocab_size > 0) else 0
        eff_vocab_cap = eff_v if (0 < eff_v < self.out_features) else self.out_features
        eff_c = max(tk, min(self.screen_k, eff_vocab_cap))

        vb = self.v_basis
        if vb.device != dev or vb.dtype != x_2d.dtype:
            vb = vb.to(device=dev, dtype=x_2d.dtype)
        h_low = self._h_low_buf[:m]
        torch.mm(x_2d, vb, out=h_low)

        s_vals = self._screen_vals_buf[:m, :eff_c].contiguous() if eff_c != self.screen_k else self._screen_vals_buf[:m]
        s_idx = self._screen_idx_buf[:m, :eff_c].contiguous() if eff_c != self.screen_k else self._screen_idx_buf[:m]

        if h_low.is_cuda and self.screen_q4.qweight.is_cuda and has_dflash_int4_ops():
            ws = get_int4_scratch_workspace(dev)
            x_q8, x_sc, x_s8, c_vals, c_idx = ws.get_buffers(
                m,
                self.screen_q4.k_pad,
                self.screen_q4.group_size,
                self.screen_q4.out_features,
                INT4_EPI_TOPK16,
            )
            int4_gemm(
                h_low,
                self.screen_q4.qweight,
                self.screen_q4.qscale,
                self.screen_q4.group_size,
                bias=self.screen_q4.bias,
                softcap=0.0,
                epilogue_mode=INT4_EPI_TOPK16,
                valid_vocab_size=eff_v,
                top_k=eff_c,
                x_q8_u32=x_q8,
                x_scale=x_sc,
                x_sum8=x_s8,
                cta_vals=c_vals,
                cta_idx=c_idx,
                out_vals=s_vals,
                out_idx=s_idx,
            )
        else:
            int4_gemm(
                h_low,
                self.screen_q4.qweight,
                self.screen_q4.qscale,
                self.screen_q4.group_size,
                bias=self.screen_q4.bias,
                softcap=0.0,
                epilogue_mode=INT4_EPI_TOPK16,
                valid_vocab_size=eff_v,
                top_k=eff_c,
                out_vals=s_vals,
                out_idx=s_idx,
            )

        tv = out_vals if out_vals is not None else torch.empty((m, tk), dtype=torch.float32, device=dev)
        ti = out_idx if out_idx is not None else torch.empty((m, tk), dtype=torch.int64, device=dev)
        int4_rescore_topk(
            x_2d,
            self.full_q4.qweight,
            self.full_q4.qscale,
            self.full_q4.group_size,
            s_idx,
            bias=self.full_q4.bias,
            valid_vocab_size=eff_v,
            softcap=cap,
            top_k=tk,
            scratch_scores=self._rescore_scores_buf[:m],
            scratch_ids=self._rescore_ids_buf[:m],
            out_vals=tv,
            out_idx=ti,
        )
        return tv, ti

    def forward_argmax(
        self,
        x: torch.Tensor,
        *,
        valid_vocab_size: int | None = None,
        softcap: float | None = None,
        d2t: torch.Tensor | None = None,
        out_tok: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, self.in_features)
        m = int(x_2d.shape[0])
        if m == 0 or m > 16:
            return self.full_q4.forward_argmax(
                x,
                valid_vocab_size=valid_vocab_size,
                softcap=softcap,
                d2t=d2t,
                out_tok=out_tok,
            )

        dev = x_2d.device
        self._ensure_scratch(dev, x_2d.dtype)
        assert self._argmax_val_buf is not None
        assert self._argmax_idx_buf is not None

        _, top1_idx = self.forward_topk(
            x_2d,
            k=1,
            valid_vocab_size=valid_vocab_size,
            softcap=softcap,
            out_vals=self._argmax_val_buf[:m],
            out_idx=self._argmax_idx_buf[:m],
        )
        toks = top1_idx.view(m)
        if d2t is not None and d2t.numel() >= self.out_features:
            toks = toks + d2t.to(device=dev, dtype=torch.int64)[toks]
        if out_tok is not None:
            out_tok.view(-1)[:m].copy_(toks.to(dtype=out_tok.dtype))
            return out_tok
        return toks.clone()


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj: nn.Module = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj: nn.Module = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj: nn.Module = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.gate_up_q4: Int4MtpLinear | None = None

    @torch.no_grad()
    def quantize_int4_(self, group_size: int = 128) -> None:
        if (
            isinstance(self.gate_proj, nn.Linear)
            and isinstance(self.up_proj, nn.Linear)
            and self.gate_proj.bias is None
            and self.up_proj.bias is None
            and self.gate_proj.weight.shape == self.up_proj.weight.shape
        ):
            fused_w = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
            self.gate_up_q4 = Int4MtpLinear.from_weight(fused_w, group_size=group_size)
            self.gate_proj = nn.Identity()
            self.up_proj = nn.Identity()
        else:
            if isinstance(self.gate_proj, nn.Linear):
                self.gate_proj = Int4MtpLinear.from_weight(
                    self.gate_proj.weight, self.gate_proj.bias, group_size=group_size
                )
            if isinstance(self.up_proj, nn.Linear):
                self.up_proj = Int4MtpLinear.from_weight(
                    self.up_proj.weight, self.up_proj.bias, group_size=group_size
                )
        if isinstance(self.down_proj, nn.Linear):
            self.down_proj = Int4MtpLinear.from_weight(
                self.down_proj.weight, self.down_proj.bias, group_size=group_size
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_q4 is not None:
            gate, up = self.gate_up_q4(x).chunk(2, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


def _build_rope_tables(
    head_dim: int,
    max_seq_len: int,
    rope_theta: float,
    device: torch.device,
    rope_scaling: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim))
    )
    scale_factor = 1.0
    if isinstance(rope_scaling, Mapping):
        rtype = str(rope_scaling.get("rope_type", rope_scaling.get("type", "default"))).lower()
        if rtype == "linear" and rope_scaling.get("factor"):
            scale_factor = float(rope_scaling["factor"])
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device) / scale_factor
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _extract_rope_theta(cfg: Mapping[str, Any], default: float = 1000000.0) -> float:
    if cfg.get("rope_theta") is not None:
        return float(cfg["rope_theta"])
    rope_params = cfg.get("rope_parameters")
    if isinstance(rope_params, Mapping) and rope_params.get("rope_theta") is not None:
        return float(rope_params["rope_theta"])
    return float(default)


def _resolve_target_embed_and_head(
    target_runner: Any,
) -> tuple[nn.Module | torch.Tensor | None, nn.Module | torch.Tensor | None]:
    if target_runner is None:
        return None, None
    embed = getattr(target_runner, "embed_tokens_module", None)
    if embed is None:
        embed = getattr(target_runner, "_embed_tokens", None)
    if embed is None:
        model = getattr(target_runner, "model", None)
        if model is not None:
            backbone = getattr(model, "model", None)
            embed = getattr(backbone, "embed_tokens", None) if backbone is not None else None
            if embed is None and hasattr(model, "get_input_embeddings"):
                embed = model.get_input_embeddings()

    lm_head = getattr(target_runner, "lm_head_module", None)
    if lm_head is None:
        lm_head = getattr(target_runner, "_lm_head", None)
    if lm_head is None:
        model = getattr(target_runner, "model", None)
        if model is not None:
            lm_head = getattr(model, "lm_head", None)
            if lm_head is None and hasattr(model, "get_output_embeddings"):
                lm_head = model.get_output_embeddings()
    return embed, lm_head


def _infer_runner_device_dtype(
    target_runner: Any,
    device: torch.device | str | None,
    dtype: torch.dtype | None,
) -> tuple[torch.device, torch.dtype]:
    eff_dev: torch.device | None = torch.device(device) if device is not None else None
    eff_dtype: torch.dtype | None = dtype
    if target_runner is not None:
        if eff_dev is None and getattr(target_runner, "device", None) is not None:
            eff_dev = torch.device(target_runner.device)
        if eff_dtype is None and getattr(target_runner, "dtype", None) is not None:
            eff_dtype = target_runner.dtype
    if eff_dev is None:
        eff_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if eff_dtype is None:
        eff_dtype = torch.bfloat16 if eff_dev.type == "cuda" else torch.float32
    return eff_dev, eff_dtype


def _infer_target_num_layers(target_runner: Any) -> int | None:
    if target_runner is None:
        return None
    n = getattr(target_runner, "num_layers", None)
    if isinstance(n, int) and n > 0:
        return n
    model = getattr(target_runner, "model", None)
    cfg = getattr(model, "config", None) if model is not None else None
    if cfg is not None:
        n_cfg = getattr(cfg, "num_hidden_layers", None)
        if isinstance(n_cfg, int) and n_cfg > 0:
            return n_cfg
    return None


def _infer_target_vocab_size(target_runner: Any) -> int | None:
    if target_runner is None:
        return None
    model = getattr(target_runner, "model", None)
    cfg = getattr(model, "config", None) if model is not None else None
    if cfg is not None:
        v = getattr(cfg, "vocab_size", None)
        if isinstance(v, int) and v > 0:
            return v
    _, lm_head = _resolve_target_embed_and_head(target_runner)
    if lm_head is not None:
        out_f = getattr(lm_head, "out_features", None)
        if isinstance(out_f, int) and out_f > 0:
            return out_f
        w = getattr(lm_head, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            return int(w.shape[0])
    return None


def _infer_target_hidden_size(target_runner: Any) -> int | None:
    if target_runner is None:
        return None
    model = getattr(target_runner, "model", None)
    cfg = getattr(model, "config", None) if model is not None else None
    if cfg is not None:
        h = getattr(cfg, "hidden_size", None)
        if isinstance(h, int) and h > 0:
            return h
    embed, _ = _resolve_target_embed_and_head(target_runner)
    if embed is not None:
        w = getattr(embed, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            return int(w.shape[1])
    return None


def _module_device(mod: nn.Module | torch.Tensor) -> torch.device:
    if isinstance(mod, torch.Tensor):
        return mod.device
    if isinstance(mod, Int4MtpLinear):
        return mod.qweight.device
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor):
        return w.device
    packed = getattr(mod, "packed", None)
    if isinstance(packed, torch.Tensor):
        return packed.device
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


def _module_dtype(mod: nn.Module | torch.Tensor, fallback: torch.dtype) -> torch.dtype:
    if isinstance(mod, torch.Tensor):
        return mod.dtype
    if isinstance(mod, Int4MtpLinear):
        return mod.dtype
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.is_floating_point():
        return w.dtype
    if hasattr(mod, "packed"):
        return fallback
    for p in mod.parameters():
        if p.is_floating_point():
            return p.dtype
    return fallback


def _call_shared_embed(
    embed: nn.Module | torch.Tensor,
    token_ids: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if isinstance(embed, torch.Tensor):
        ids = (
            token_ids
            if (token_ids.device == embed.device and token_ids.dtype == torch.long)
            else token_ids.to(device=embed.device, dtype=torch.long)
        )
        out = F.embedding(ids, embed)
    else:
        emb_dev = _module_device(embed)
        ids = (
            token_ids
            if (token_ids.device == emb_dev and token_ids.dtype == torch.long)
            else token_ids.to(device=emb_dev, dtype=torch.long)
        )
        out = embed(ids)
    if out.device != device or out.dtype != dtype:
        out = out.to(device=device, dtype=dtype)
    return out


def _call_shared_lm_head(
    lm_head: nn.Module | torch.Tensor,
    hidden: torch.Tensor,
    *,
    softcap: float | None = None,
) -> torch.Tensor:
    if isinstance(lm_head, torch.Tensor):
        w = lm_head
        inp = (
            hidden
            if (hidden.device == w.device and hidden.dtype == w.dtype)
            else hidden.to(device=w.device, dtype=w.dtype)
        )
        logits = F.linear(inp, w)
    else:
        head_dev = _module_device(lm_head)
        head_dtype = _module_dtype(lm_head, hidden.dtype)
        inp = (
            hidden
            if (hidden.device == head_dev and hidden.dtype == head_dtype)
            else hidden.to(device=head_dev, dtype=head_dtype)
        )
        logits = lm_head(inp)
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    return logits


def _concat_target_features(
    target_features: Any,
    layer_ids: Sequence[int],
    *,
    expected_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if target_features is None:
        return None
    if isinstance(target_features, torch.Tensor):
        t = target_features.detach()
        if t.ndim == 2:
            t = t.unsqueeze(0)
        if t.ndim != 3:
            raise ValueError(f"target_features tensor must be 2D or 3D, got shape {tuple(t.shape)}")
        if int(t.shape[-1]) != expected_dim:
            raise ValueError(
                f"target_features last dim ({int(t.shape[-1])}) != expected ({expected_dim})"
            )
        return t if (t.device == device and t.dtype == dtype) else t.to(device=device, dtype=dtype)

    if isinstance(target_features, Mapping):
        chunks = [target_features[int(lid)] for lid in layer_ids]
    elif isinstance(target_features, Sequence):
        chunks = list(target_features)
    else:
        raise TypeError(f"unsupported target_features container: {type(target_features).__name__}")

    if not chunks:
        return None
    normed: list[torch.Tensor] = []
    for ch in chunks:
        t = ch.detach()
        if t.ndim == 2:
            t = t.unsqueeze(0)
        if t.ndim != 3:
            raise ValueError(f"each target feature tensor must be 2D or 3D, got {tuple(t.shape)}")
        normed.append(t if (t.device == device and t.dtype == dtype) else t.to(device=device, dtype=dtype))
    cat = torch.cat(normed, dim=-1)
    if int(cat.shape[-1]) != expected_dim:
        raise ValueError(
            f"concatenated target_features dim ({int(cat.shape[-1])}) != expected ({expected_dim})"
        )
    return cat


def _sample_token_and_dist(
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> tuple[int, _DraftDistribution, float]:
    logits_v = logits_1d.detach()
    has_valid_slice = (
        valid_vocab_size is not None and 0 < int(valid_vocab_size) < int(logits_v.shape[-1])
    )
    if temperature <= 0.0:
        eff = logits_v[: int(valid_vocab_size)] if has_valid_slice else logits_v
        tok = int(torch.argmax(eff).item())
        dist = _DraftDistribution(token_id=tok, prob_of_token=1.0, is_point_mass=True)
        return tok, dist, 1.0
    vec = logits_v.to(dtype=torch.float32)
    if has_valid_slice:
        vec = vec.clone()
        vec[int(valid_vocab_size) :] = float("-inf")
    probs = _logits_to_probs(vec, temperature=temperature, top_p=top_p)
    tok = _sample_from_probs(probs, rng=rng)
    p_tok = float(probs[tok].item())
    dist = _DraftDistribution(
        token_id=tok,
        prob_of_token=p_tok,
        full_probs=probs,
        is_point_mass=False,
    )
    return tok, dist, p_tok


def _sample_batch_tokens_and_dists(
    logits_2d: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> tuple[list[int], list[_DraftDistribution], list[float]]:
    k_eff = int(logits_2d.shape[0])
    if k_eff <= 0:
        return [], [], []
    logits_v = logits_2d.detach()
    has_valid_slice = (
        valid_vocab_size is not None and 0 < int(valid_vocab_size) < int(logits_v.shape[-1])
    )
    if temperature <= 0.0:
        eff = logits_v[:, : int(valid_vocab_size)] if has_valid_slice else logits_v
        tok_ids = [int(t) for t in torch.argmax(eff, dim=-1).cpu().tolist()]
        dists = [
            _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
            for t in tok_ids
        ]
        return tok_ids, dists, [1.0] * k_eff

    vec = logits_v.to(dtype=torch.float32)
    if has_valid_slice:
        vec = vec.clone()
        vec[:, int(valid_vocab_size) :] = float("-inf")
    scaled = vec / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < top_p
        keep[:, 0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs = torch.zeros_like(scaled)
        probs.scatter_(-1, sorted_idx, filtered)
    else:
        probs = torch.softmax(scaled, dim=-1)

    if rng is not None and probs.device.type != "cpu":
        probs_cpu = probs.cpu()
        sampled_t = torch.multinomial(probs_cpu, 1, generator=rng).squeeze(-1)
        row_idx_cpu = torch.arange(k_eff, dtype=torch.long)
        tok_ids = [int(t) for t in sampled_t.tolist()]
        p_toks = [float(p) for p in probs_cpu[row_idx_cpu, sampled_t].tolist()]
    else:
        sampled_t = torch.multinomial(probs, 1, generator=rng).squeeze(-1)
        row_idx = torch.arange(k_eff, device=probs.device, dtype=torch.long)
        p_toks_t = probs[row_idx, sampled_t]
        packed = torch.stack((sampled_t.to(torch.float64), p_toks_t.to(torch.float64)), dim=0).cpu().tolist()
        tok_ids = [int(t) for t in packed[0]]
        p_toks = [float(p) for p in packed[1]]

    dists = [
        _DraftDistribution(
            token_id=tok_ids[i],
            prob_of_token=p_toks[i],
            full_probs=probs[i],
            is_point_mass=False,
        )
        for i in range(k_eff)
    ]
    return tok_ids, dists, p_toks


def _read_config_json(repo_or_path: str | Path) -> dict[str, Any]:
    p = Path(repo_or_path)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    if p.is_dir():
        cfg_file = p / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"config.json not found in {p}")
        return json.loads(cfg_file.read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(repo_id=str(repo_or_path), filename="config.json")
    return json.loads(Path(cfg_path).read_text(encoding="utf-8"))


def _load_weights_dict(repo_or_path: str | Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file as st_load_file

    p = Path(repo_or_path)
    if p.is_dir():
        st_idx = p / "model.safetensors.index.json"
        if st_idx.is_file():
            idx_data = json.loads(st_idx.read_text(encoding="utf-8"))
            files = sorted(set(idx_data.get("weight_map", {}).values()))
            sd: dict[str, torch.Tensor] = {}
            for fn in files:
                sd.update(st_load_file(str(p / fn), device="cpu"))
            return sd
        st_single = p / "model.safetensors"
        if st_single.is_file():
            return dict(st_load_file(str(st_single), device="cpu"))
        st_glob = sorted(p.glob("*.safetensors"))
        if st_glob:
            sd = {}
            for fp in st_glob:
                sd.update(st_load_file(str(fp), device="cpu"))
            return sd
        bin_idx = p / "pytorch_model.bin.index.json"
        if bin_idx.is_file():
            idx_data = json.loads(bin_idx.read_text(encoding="utf-8"))
            files = sorted(set(idx_data.get("weight_map", {}).values()))
            sd = {}
            for fn in files:
                sd.update(torch.load(str(p / fn), map_location="cpu", weights_only=True))
            return sd
        bin_single = p / "pytorch_model.bin"
        if bin_single.is_file():
            return dict(torch.load(str(bin_single), map_location="cpu", weights_only=True))
        raise FileNotFoundError(f"no safetensors or pytorch_model.bin found in {p}")

    from huggingface_hub import hf_hub_download, list_repo_files

    repo_id = str(repo_or_path)
    files = set(list_repo_files(repo_id))
    if "model.safetensors.index.json" in files:
        idx_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json")
        idx_data = json.loads(Path(idx_path).read_text(encoding="utf-8"))
        shard_names = sorted(set(idx_data.get("weight_map", {}).values()))
        sd = {}
        for fn in shard_names:
            fp = hf_hub_download(repo_id=repo_id, filename=fn)
            sd.update(st_load_file(fp, device="cpu"))
        return sd
    if "model.safetensors" in files:
        fp = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        return dict(st_load_file(fp, device="cpu"))
    st_remote = sorted(f for f in files if f.endswith(".safetensors") and "/" not in f)
    if st_remote:
        sd = {}
        for fn in st_remote:
            fp = hf_hub_download(repo_id=repo_id, filename=fn)
            sd.update(st_load_file(fp, device="cpu"))
        return sd
    if "pytorch_model.bin.index.json" in files:
        idx_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin.index.json")
        idx_data = json.loads(Path(idx_path).read_text(encoding="utf-8"))
        shard_names = sorted(set(idx_data.get("weight_map", {}).values()))
        sd = {}
        for fn in shard_names:
            fp = hf_hub_download(repo_id=repo_id, filename=fn)
            sd.update(torch.load(fp, map_location="cpu", weights_only=True))
        return sd
    if "pytorch_model.bin" in files:
        fp = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
        return dict(torch.load(fp, map_location="cpu", weights_only=True))
    raise FileNotFoundError(f"no supported weight files found in HF repo {repo_id!r}")


def _drafter_int4_enabled() -> bool:
    return os.environ.get("MATE_DRAFTER_INT4", "1").strip() != "0"


def _parameter_bytes(module: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        ptr = p.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += p.numel() * p.element_size()
    return total


def _dense_lm_head_weight_bias_from(
    lm_head: nn.Module | torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if isinstance(lm_head, torch.Tensor):
        if lm_head.ndim == 2 and lm_head.is_floating_point():
            return lm_head, None
        return None, None
    if isinstance(lm_head, nn.Linear):
        w = lm_head.weight
        if isinstance(w, torch.Tensor) and w.ndim == 2 and w.is_floating_point():
            return w, lm_head.bias
    return None, None


def _lm_head_bytes(lm_head: nn.Module | torch.Tensor | None) -> int:
    w, b = _dense_lm_head_weight_bias_from(lm_head)
    if w is None:
        if isinstance(lm_head, nn.Module):
            return _parameter_bytes(lm_head)
        return 0
    total = w.numel() * w.element_size()
    if isinstance(b, torch.Tensor):
        total += b.numel() * b.element_size()
    return total


def _maybe_quantize_drafter(
    module: nn.Module,
    draft_bits: int | None,
    *,
    quantize_lm_head: bool = False,
) -> None:
    if draft_bits is None:
        return
    bits_i = int(draft_bits)
    if bits_i in (0, 16):
        return
    if bits_i not in (2, 3, 4):
        raise ValueError(f"draft_bits must be None, 2, 3, or 4, got {draft_bits}")
    policy = RoleQuantPolicy(dense_bits=bits_i, trellis_depth=10)
    lm_mode = "trellis4" if quantize_lm_head else "skip"
    quantize_model(
        module,
        policy=policy,
        mode="mse",
        skip_names=("lm_head", "embed_tokens"),
        lm_head_mode=lm_mode,
    )


@dataclass(slots=True)
class DFlashHFConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    block_size: int = 16
    mask_token_id: int = 151669
    target_layer_ids: tuple[int, ...] = (1, 9, 17, 25, 33)
    target_hidden_size: int | None = None
    attention_bias: bool = False
    qk_norm: bool = True
    has_final_norm: bool = True
    vocab_size: int | None = None
    rope_scaling: dict[str, Any] | None = None
    conv_kernel_size: int | None = None
    conv_group_size: int | None = None
    selector_rank: int | None = None
    selector_top_k: int | None = None
    sliding_window: int | None = None

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        num_target_layers: int | None = None,
        target_hidden_size: int | None = None,
        vocab_size: int | None = None,
    ) -> DFlashHFConfig:
        base: dict[str, Any] = {}
        tlc = raw.get("transformer_layer_config")
        if isinstance(tlc, Mapping):
            base.update(tlc)
        base.update(raw)
        df_cfg = raw.get("dflash_config")
        if not isinstance(df_cfg, Mapping):
            df_cfg = {}

        hidden_size = int(base["hidden_size"])
        intermediate_size = int(base["intermediate_size"])
        num_hidden_layers = int(base.get("num_hidden_layers", 5))
        num_attention_heads = int(base["num_attention_heads"])
        num_key_value_heads = int(base.get("num_key_value_heads", num_attention_heads))
        head_dim = int(base.get("head_dim", hidden_size // num_attention_heads))
        rms_norm_eps = float(base.get("rms_norm_eps", 1e-6))
        rope_theta = _extract_rope_theta(base, default=1000000.0)
        max_pos = int(base.get("max_position_embeddings", 32768))
        block_size = int(df_cfg.get("block_size", base.get("block_size", 16)))
        mask_token_id = int(df_cfg.get("mask_token_id", base.get("mask_token_id", 151669)))

        raw_taps = df_cfg.get("target_layer_ids", base.get("target_layer_ids"))
        taps_one_based = False
        if raw_taps is None:
            raw_aux = df_cfg.get("aux_hidden_state_layer_ids") or base.get("aux_hidden_state_layer_ids")
            if raw_aux is not None:
                raw_taps = raw_aux
                taps_one_based = True
        if raw_taps is None:
            spec_cfg = raw.get("speculators_config")
            if isinstance(spec_cfg, Mapping):
                ver_cfg = spec_cfg.get("verifier")
                if isinstance(ver_cfg, Mapping):
                    raw_taps = ver_cfg.get("target_layer_ids")
                    if raw_taps is None:
                        raw_aux = ver_cfg.get("aux_hidden_state_layer_ids")
                        if raw_aux is not None:
                            raw_taps = raw_aux
                            taps_one_based = True
        if raw_taps is not None:
            if taps_one_based:
                max_idx = (int(num_target_layers) - 1) if num_target_layers is not None else None
                taps = tuple(
                    min(max_idx, max(0, int(x) - 1)) if max_idx is not None else max(0, int(x) - 1)
                    for x in raw_taps
                )
            else:
                taps = tuple(int(x) for x in raw_taps)
        else:
            n_tgt = num_target_layers
            if n_tgt is None:
                n_tgt = int(df_cfg.get("num_target_layers", base.get("num_target_layers", 36)))
            taps = tuple(build_target_layer_ids(int(n_tgt), num_hidden_layers))

        t_hidden = target_hidden_size
        if t_hidden is None and base.get("target_hidden_size") is not None:
            t_hidden = int(base["target_hidden_size"])
        if t_hidden is None:
            t_hidden = hidden_size

        eff_vocab = vocab_size
        if eff_vocab is None and base.get("vocab_size") is not None:
            eff_vocab = int(base["vocab_size"])

        raw_rs = base.get("rope_scaling")
        rope_scaling = dict(raw_rs) if isinstance(raw_rs, Mapping) else None

        def _opt_int(key: str) -> int | None:
            val = df_cfg.get(key, base.get(key))
            return int(val) if val is not None else None

        sliding_window = _opt_int("sliding_window") if base.get("use_sliding_window", False) else None

        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            max_position_embeddings=max_pos,
            block_size=block_size,
            mask_token_id=mask_token_id,
            target_layer_ids=taps,
            target_hidden_size=t_hidden,
            attention_bias=bool(base.get("attention_bias", False)),
            qk_norm=bool(base.get("qk_norm", True)),
            has_final_norm=bool(base.get("has_final_norm", True)),
            vocab_size=eff_vocab,
            rope_scaling=rope_scaling,
            conv_kernel_size=_opt_int("conv_kernel_size"),
            conv_group_size=_opt_int("conv_group_size"),
            selector_rank=_opt_int("selector_rank"),
            selector_top_k=_opt_int("selector_top_k"),
            sliding_window=sliding_window,
        )


class Qwen3DFlashAttention(nn.Module):
    def __init__(self, config: DFlashHFConfig) -> None:
        super().__init__()
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self._kv_out_dim = self.num_kv_heads * self.head_dim
        self.scaling = 1.0 / math.sqrt(float(self.head_dim))
        self.q_proj: nn.Module = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj: nn.Module = nn.Linear(
            config.hidden_size, self._kv_out_dim, bias=config.attention_bias
        )
        self.v_proj: nn.Module = nn.Linear(
            config.hidden_size, self._kv_out_dim, bias=config.attention_bias
        )
        self.kv_proj_q4: Int4MtpLinear | None = None
        self.o_proj: nn.Module = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.sliding_window: int | None = (
            int(config.sliding_window) if config.sliding_window is not None and config.sliding_window > 0 else None
        )
        self.q_norm: _RMSNorm | None = (
            _RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.k_norm: _RMSNorm | None = (
            _RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )

    def forward(
        self,
        h_norm: torch.Tensor,
        target_ctx: torch.Tensor | None,
        *,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_len: int,
    ) -> torch.Tensor:
        block_len = int(h_norm.shape[1])
        ctx_len = int(target_ctx.shape[1]) if target_ctx is not None else 0
        total_new = ctx_len + block_len
        end_pos = cache_len + total_new

        q = self.q_proj(h_norm).view(1, block_len, self.num_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        q = q.transpose(1, 2)

        if self.kv_proj_q4 is not None:
            kv_in = (
                torch.cat((target_ctx, h_norm), dim=1)
                if (target_ctx is not None and ctx_len > 0)
                else h_norm
            )
            k_cat, v_cat = self.kv_proj_q4(kv_in).split(self._kv_out_dim, dim=-1)
        elif target_ctx is not None and ctx_len > 0:
            # Keep quantized TrellisLinear batches <= 16 so they stay on the fused GEMV/GEMM kernel.
            fuse_kv_in = (
                (
                    isinstance(self.k_proj, (nn.Linear, Int4MtpLinear))
                    and isinstance(self.v_proj, (nn.Linear, Int4MtpLinear))
                )
                or (total_new <= 16)
            )
            if fuse_kv_in:
                kv_in = torch.cat((target_ctx, h_norm), dim=1)
                k_cat = self.k_proj(kv_in)
                v_cat = self.v_proj(kv_in)
            else:
                k_cat = torch.cat((self.k_proj(target_ctx), self.k_proj(h_norm)), dim=1)
                v_cat = torch.cat((self.v_proj(target_ctx), self.v_proj(h_norm)), dim=1)
        else:
            k_cat = self.k_proj(h_norm)
            v_cat = self.v_proj(h_norm)

        k_cat = k_cat.view(1, total_new, self.num_kv_heads, self.head_dim)
        if self.k_norm is not None:
            k_cat = self.k_norm(k_cat)
        k_cat = k_cat.transpose(1, 2)
        v_cat = v_cat.view(1, total_new, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rotary(q, cos_q, sin_q)
        k_cat = _apply_rotary(k_cat, cos_k, sin_k)

        # Write committed context + temporary noise into static KV slots to avoid concat.
        # Caller advances _cache_len only by ctx_len so noise slots are overwritten next step.
        k_cache[:, :, cache_len:end_pos, :].copy_(
            k_cat if k_cat.dtype == k_cache.dtype else k_cat.to(dtype=k_cache.dtype)
        )
        v_cache[:, :, cache_len:end_pos, :].copy_(
            v_cat if v_cat.dtype == v_cache.dtype else v_cat.to(dtype=v_cache.dtype)
        )

        win_start = max(0, end_pos - self.sliding_window) if self.sliding_window is not None else 0
        k_all = k_cache[:, :, win_start:end_pos, :]
        v_all = v_cache[:, :, win_start:end_pos, :]
        if k_all.dtype != q.dtype:
            k_all = k_all.to(dtype=q.dtype)
        if v_all.dtype != q.dtype:
            v_all = v_all.to(dtype=q.dtype)

        attn_out = F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=None,
            is_causal=False,
            scale=self.scaling,
            enable_gqa=(self.num_heads != self.num_kv_heads),
        )
        attn_out = attn_out.transpose(1, 2).reshape(1, block_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)

    def forward_static(
        self,
        h_norm: torch.Tensor,
        target_ctx_pad: torch.Tensor,
        *,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        state_i32: torch.Tensor,
        max_ctx: int,
        partial_out: torch.Tensor | None = None,
        partial_m: torch.Tensor | None = None,
        partial_l: torch.Tensor | None = None,
        attn_out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        block_len = int(h_norm.shape[1])
        total_kv = int(max_ctx) + block_len

        q = self.q_proj(h_norm).view(1, block_len, self.num_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        q = q.transpose(1, 2)

        if self.kv_proj_q4 is not None:
            kv_in = torch.cat((target_ctx_pad, h_norm), dim=1)
            k_cat, v_cat = self.kv_proj_q4(kv_in).split(self._kv_out_dim, dim=-1)
        else:
            fuse_kv_in = (
                isinstance(self.k_proj, (nn.Linear, Int4MtpLinear))
                and isinstance(self.v_proj, (nn.Linear, Int4MtpLinear))
            ) or (total_kv <= 16)
            if fuse_kv_in:
                kv_in = torch.cat((target_ctx_pad, h_norm), dim=1)
                k_cat = self.k_proj(kv_in)
                v_cat = self.v_proj(kv_in)
            else:
                k_cat = torch.cat((self.k_proj(target_ctx_pad), self.k_proj(h_norm)), dim=1)
                v_cat = torch.cat((self.v_proj(target_ctx_pad), self.v_proj(h_norm)), dim=1)

        k_cat = k_cat.view(1, total_kv, self.num_kv_heads, self.head_dim)
        if self.k_norm is not None:
            k_cat = self.k_norm(k_cat)
        k_cat = k_cat.transpose(1, 2)
        v_cat = v_cat.view(1, total_kv, self.num_kv_heads, self.head_dim).transpose(1, 2)

        dflash_rope_kv_append(
            q,
            k_cat,
            v_cat,
            cos_cache,
            sin_cache,
            k_cache,
            v_cache,
            state_i32,
            max_ctx,
        )
        attn_merged = dflash_gqa_attn(
            q,
            k_cache,
            v_cache,
            state_i32,
            scale=self.scaling,
            sliding_window=self.sliding_window or 0,
            partial_out=partial_out,
            partial_m=partial_m,
            partial_l=partial_l,
            out=attn_out_buf,
        )
        return self.o_proj(attn_merged)


def _grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    *,
    tap_idx: int = 0,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    return dflash2_grouped_dynamic_conv(
        hidden,
        dynamic,
        base,
        group_size,
        tap_idx=tap_idx,
        residual=residual,
    )


class _GroupedDynamicCausalConv(nn.Module):
    """DFlash 2 two-tap grouped dynamic causal convolution (pre/post sublayer)."""

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        groups = hidden_size // self.group_size
        self.base_kernel = nn.Parameter(torch.empty(2, self.kernel_size, hidden_size))
        self.kernel_projection: nn.Module = nn.Linear(
            hidden_size, 2 * self.kernel_size * groups, bias=False
        )

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).view(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        out0 = dflash2_grouped_dynamic_conv(
            hidden,
            dynamic,
            self.base_kernel,
            self.group_size,
            tap_idx=0,
        )
        return out0, dynamic[..., 1, :, :]

    def finish(
        self,
        hidden: torch.Tensor,
        dynamic: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tap = 1 if (self.base_kernel.ndim == 3 and dynamic.ndim == 5) else 0
        base = self.base_kernel if dynamic.ndim == 5 else self.base_kernel[1]
        return dflash2_grouped_dynamic_conv(
            hidden,
            dynamic,
            base,
            self.group_size,
            tap_idx=tap,
            residual=residual,
        )


class _DFlash2CandidateSelector(nn.Module):
    """DFlash 2 bilinear candidate path selector over top-k unary draft logits."""

    def __init__(self, vocab_size: int, hidden_size: int, rank: int, top_k: int) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Embedding(int(vocab_size), int(rank))
        self.successor_codebook = nn.Embedding(int(vocab_size), int(rank))
        self.hidden_projection: nn.Module = nn.Linear(int(hidden_size), int(rank), bias=False)
        self._rng_seed: int = 0x517CC1B727220A95
        self._scratch_dev: torch.device | None = None
        self._anchor_buf: torch.Tensor | None = None
        self._anchor_cpu: torch.Tensor = torch.zeros((1,), dtype=torch.int64)
        self._step_counter: torch.Tensor | None = None
        self._out_tokens: torch.Tensor | None = None
        self._out_probs: torch.Tensor | None = None
        self._out_sub_probs: torch.Tensor | None = None
        self._u_rand_buf: torch.Tensor | None = None
        self._packed_out: torch.Tensor | None = None

    def _ensure_scratch(self, device: torch.device, k_steps: int, c_cnt: int) -> None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        k_cap = max(16, int(k_steps))
        c_cap = max(16, int(c_cnt))
        if (
            self._scratch_dev != device
            or self._anchor_buf is None
            or self._step_counter is None
            or self._out_tokens is None
            or self._out_tokens.shape[0] < k_cap
            or self._out_sub_probs is None
            or self._out_sub_probs.shape[0] < k_cap
            or self._out_sub_probs.shape[1] < c_cap
        ):
            self._scratch_dev = device
            self._anchor_buf = torch.zeros((1,), dtype=torch.int64, device=device)
            self._step_counter = torch.zeros((1,), dtype=torch.int64, device=device)
            self._out_tokens = torch.empty((k_cap,), dtype=torch.int64, device=device)
            self._out_probs = torch.empty((k_cap,), dtype=torch.float32, device=device)
            self._out_sub_probs = torch.empty((k_cap, c_cap), dtype=torch.float32, device=device)
            self._u_rand_buf = torch.empty((k_cap,), dtype=torch.float32, device=device)
            self._packed_out = torch.empty((2, k_cap), dtype=torch.float64, device=device)

    def select_tensors(
        self,
        hidden: torch.Tensor,
        unary: torch.Tensor,
        candidates: torch.Tensor,
        anchor_id_buf: torch.Tensor,
        *,
        temperature: float = 0.0,
        u_rand: torch.Tensor | None = None,
        out_tokens: torch.Tensor | None = None,
        out_probs: torch.Tensor | None = None,
        out_sub_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_steps = int(hidden.shape[1]) if hidden.ndim == 3 else int(hidden.shape[0])
        c_cnt = int(unary.shape[-1])
        self._ensure_scratch(hidden.device, k_steps, c_cnt)
        h_proj = self.hidden_projection(hidden)
        tok_out = out_tokens if out_tokens is not None else self._out_tokens[:k_steps]  # type: ignore[index]
        prob_out = out_probs if out_probs is not None else self._out_probs[:k_steps]  # type: ignore[index]
        sub_out = (
            out_sub_probs
            if out_sub_probs is not None
            else self._out_sub_probs[:k_steps, :c_cnt].contiguous()  # type: ignore[index]
        )
        return dflash2_candidate_selector(
            h_proj,
            unary,
            candidates,
            self.predecessor_codebook.weight,
            self.successor_codebook.weight,
            anchor_id_buf,
            temperature=temperature,
            u_rand=u_rand,
            seed=self._rng_seed,
            step_counter=self._step_counter,
            out_tokens=tok_out,
            out_probs=prob_out,
            out_sub_probs=sub_out,
        )

    def select_tree_tensors(
        self,
        hidden: torch.Tensor,
        unary: torch.Tensor,
        candidates: torch.Tensor,
        anchor_id_buf: torch.Tensor,
        *,
        tree_temperature: float = 1.0,
        max_nodes: int = 16,
        out_tokens: torch.Tensor,
        out_parent_idx: torch.Tensor,
        out_pos_offsets: torch.Tensor,
        out_mask_bits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from .cuda_ext._ops_spec import dflash2_selector_tree

        h_proj = self.hidden_projection(hidden)
        return dflash2_selector_tree(
            h_proj,
            unary,
            candidates,
            self.predecessor_codebook.weight,
            self.successor_codebook.weight,
            anchor_id_buf,
            tree_temperature=float(tree_temperature),
            max_nodes=int(max_nodes),
            out_tokens=out_tokens,
            out_parent_idx=out_parent_idx,
            out_pos_offsets=out_pos_offsets,
            out_mask_bits=out_mask_bits,
        )

    def select_from_topk(
        self,
        hidden: torch.Tensor,
        unary: torch.Tensor,
        candidates: torch.Tensor,
        anchor_id: int,
        *,
        temperature: float = 0.0,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        k_steps = int(hidden.shape[1])
        if k_steps <= 0:
            return [], [], []
        c_cnt = int(unary.shape[-1])
        dev = hidden.device
        self._ensure_scratch(dev, k_steps, c_cnt)
        assert self._anchor_buf is not None
        assert self._out_tokens is not None
        assert self._out_probs is not None
        assert self._out_sub_probs is not None
        assert self._u_rand_buf is not None
        assert self._packed_out is not None

        self._anchor_cpu[0] = int(anchor_id)
        self._anchor_buf.copy_(self._anchor_cpu)

        u_rand: torch.Tensor | None = None
        if temperature > 0.0 and rng is not None:
            gen_dev = rng.device if hasattr(rng, "device") else torch.device("cpu")
            u_cpu = torch.rand((k_steps,), generator=rng, dtype=torch.float32, device=gen_dev)
            u_rand = self._u_rand_buf[:k_steps]
            u_rand.copy_(u_cpu)

        sub_view = (
            self._out_sub_probs[:k_steps]
            if self._out_sub_probs.shape[1] == c_cnt
            else torch.empty((k_steps, c_cnt), dtype=torch.float32, device=dev)
        )
        tok_out, prob_out, sub_out = self.select_tensors(
            hidden,
            unary,
            candidates,
            self._anchor_buf,
            temperature=temperature,
            u_rand=u_rand,
            out_tokens=self._out_tokens[:k_steps],
            out_probs=self._out_probs[:k_steps],
            out_sub_probs=sub_view,
        )

        if temperature <= 0.0:
            path_tokens = [int(t) for t in tok_out.tolist()]
            dists = [
                _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
                for t in path_tokens
            ]
            return path_tokens, dists, [1.0] * k_steps

        self._packed_out[0, :k_steps].copy_(tok_out.to(torch.float64))
        self._packed_out[1, :k_steps].copy_(prob_out.to(torch.float64))
        packed_rows = self._packed_out[:, :k_steps].tolist()
        path_tokens = [int(t) for t in packed_rows[0]]
        confs = [float(p) for p in packed_rows[1]]
        cand_2d = candidates[0] if candidates.ndim == 3 else candidates
        sub_saved = sub_out.clone()
        dists = [
            _DraftDistribution(
                token_id=path_tokens[pos],
                prob_of_token=confs[pos],
                sub_probs=sub_saved[pos],
                top_token_ids=cand_2d[pos],
                is_point_mass=False,
            )
            for pos in range(k_steps)
        ]
        return path_tokens, dists, confs

    def select(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_id: int,
        *,
        temperature: float = 0.0,
        valid_vocab_size: int | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        # hidden: [1, K, H], logits: [1, K, V]
        logits_eff = logits
        if valid_vocab_size is not None and 0 < int(valid_vocab_size) < int(logits.shape[-1]):
            logits_eff = logits[:, :, : int(valid_vocab_size)]
        eff_k = min(self.top_k, int(logits_eff.shape[-1]))
        unary, candidates = torch.topk(logits_eff, eff_k, dim=-1, largest=True, sorted=True)
        return self.select_from_topk(
            hidden,
            unary,
            candidates,
            anchor_id,
            temperature=temperature,
            rng=rng,
        )


class Qwen3DFlashDecoderLayer(nn.Module):
    def __init__(self, config: DFlashHFConfig) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen3DFlashAttention(config)
        self.mlp = _SwiGLUMLP(config.hidden_size, config.intermediate_size, bias=False)
        if config.conv_kernel_size is not None and config.conv_group_size is not None:
            self.attention_conv: _GroupedDynamicCausalConv | None = _GroupedDynamicCausalConv(
                config.hidden_size, config.conv_kernel_size, config.conv_group_size
            )
            self.mlp_conv: _GroupedDynamicCausalConv | None = _GroupedDynamicCausalConv(
                config.hidden_size, config.conv_kernel_size, config.conv_group_size
            )
        else:
            self.attention_conv = None
            self.mlp_conv = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_ctx: torch.Tensor | None,
        *,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_len: int,
    ) -> torch.Tensor:
        residual = hidden_states
        h_norm = self.input_layernorm(hidden_states)
        attn_kernel = None
        if self.attention_conv is not None:
            h_norm, attn_kernel = self.attention_conv.prepare(h_norm)
        attn_out = self.self_attn(
            h_norm,
            target_ctx,
            cos_q=cos_q,
            sin_q=sin_q,
            cos_k=cos_k,
            sin_k=sin_k,
            k_cache=k_cache,
            v_cache=v_cache,
            cache_len=cache_len,
        )
        if attn_kernel is not None and self.attention_conv is not None:
            hidden_states = self.attention_conv.finish(attn_out, attn_kernel, residual=residual)
        else:
            hidden_states = residual + attn_out
        residual = hidden_states
        m_in = self.post_attention_layernorm(hidden_states)
        mlp_kernel = None
        if self.mlp_conv is not None:
            m_in, mlp_kernel = self.mlp_conv.prepare(m_in)
        mlp_out = self.mlp(m_in)
        if mlp_kernel is not None and self.mlp_conv is not None:
            hidden_states = self.mlp_conv.finish(mlp_out, mlp_kernel, residual=residual)
        else:
            hidden_states = residual + mlp_out
        return hidden_states

    def forward_static(
        self,
        hidden_states: torch.Tensor,
        target_ctx_pad: torch.Tensor,
        *,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        state_i32: torch.Tensor,
        max_ctx: int,
        partial_out: torch.Tensor | None = None,
        partial_m: torch.Tensor | None = None,
        partial_l: torch.Tensor | None = None,
        attn_out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h_norm = self.input_layernorm(hidden_states)
        attn_kernel = None
        if self.attention_conv is not None:
            h_norm, attn_kernel = self.attention_conv.prepare(h_norm)
        attn_out = self.self_attn.forward_static(
            h_norm,
            target_ctx_pad,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            k_cache=k_cache,
            v_cache=v_cache,
            state_i32=state_i32,
            max_ctx=max_ctx,
            partial_out=partial_out,
            partial_m=partial_m,
            partial_l=partial_l,
            attn_out_buf=attn_out_buf,
        )
        if attn_kernel is not None and self.attention_conv is not None:
            hidden_states = self.attention_conv.finish(attn_out, attn_kernel, residual=residual)
        else:
            hidden_states = residual + attn_out
        residual = hidden_states
        m_in = self.post_attention_layernorm(hidden_states)
        mlp_kernel = None
        if self.mlp_conv is not None:
            m_in, mlp_kernel = self.mlp_conv.prepare(m_in)
        mlp_out = self.mlp(m_in)
        if mlp_kernel is not None and self.mlp_conv is not None:
            hidden_states = self.mlp_conv.finish(mlp_out, mlp_kernel, residual=residual)
        else:
            hidden_states = residual + mlp_out
        return hidden_states


class HFDFlashDrafter(nn.Module):
    """HuggingFace DFlash block-diffusion drafter (z-lab and speculators checkpoints).

    Shares the target model's embed_tokens and lm_head without copying their weights,
    maintains a pre-allocated static KV cache per draft layer with O(1) rollback, and
    emits exact _DraftDistribution records for lossless greedy and stochastic verify.
    """

    is_fixed_block_drafter: bool = True

    def __init__(
        self,
        config: DFlashHFConfig,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor,
        max_seq_len: int = 4096,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        final_logit_softcapping: float | None = None,
        valid_vocab_size: int | None = None,
        special_token_ids: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.config = config
        self.block_size = int(config.block_size)
        self.mask_token_id = int(config.mask_token_id)
        self.max_seq_len = int(max_seq_len)
        self._kv_capacity = self.max_seq_len + self.block_size
        self._final_logit_softcapping = final_logit_softcapping
        self.valid_vocab_size = valid_vocab_size if valid_vocab_size is not None else config.vocab_size
        self._special_token_ids: tuple[int, ...] = tuple(
            sorted({int(t) for t in special_token_ids if int(t) >= 0})
        )

        # Store shared target modules and optional INT4 draft head outside _modules so state_dict stays unchanged.
        object.__setattr__(self, "_shared_embed_tokens", embed_tokens)
        object.__setattr__(self, "_shared_lm_head", lm_head)
        object.__setattr__(self, "_draft_int4_lm_head", None)
        self.quantized_int4: bool = False

        t_hidden = config.target_hidden_size if config.target_hidden_size is not None else config.hidden_size
        self._fc_in_dim = len(config.target_layer_ids) * int(t_hidden)
        self.fc: nn.Module = nn.Linear(self._fc_in_dim, config.hidden_size, bias=False)
        self.hidden_norm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [Qwen3DFlashDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm: nn.Module = (
            _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.has_final_norm
            else nn.Identity()
        )
        vocab_sz = self.valid_vocab_size or config.vocab_size
        if (
            config.selector_rank is not None
            and config.selector_top_k is not None
            and vocab_sz is not None
        ):
            self.candidate_selector: _DFlash2CandidateSelector | None = _DFlash2CandidateSelector(
                vocab_size=int(vocab_sz),
                hidden_size=config.hidden_size,
                rank=config.selector_rank,
                top_k=config.selector_top_k,
            )
        else:
            self.candidate_selector = None

        pin_host = torch.cuda.is_available()
        self._propose_graph: Any = None
        self._propose_graphs: dict[tuple[int, float], Any] = {}
        self._tree_graphs: dict[tuple[int, int, float], Any] = {}
        self._cg_pool: Any = None
        self._cuda_graph_failed: bool = False
        self._cg_state_i32: torch.Tensor | None = None
        self._cg_state_cpu: torch.Tensor = torch.zeros((2,), dtype=torch.int32, pin_memory=pin_host)
        self._cg_anchor_buf: torch.Tensor | None = None
        self._cg_anchor_cpu: torch.Tensor = torch.zeros((1,), dtype=torch.int64, pin_memory=pin_host)
        self._cg_raw_ctx_buf: torch.Tensor | None = None
        self._cg_attn_partial_out: torch.Tensor | None = None
        self._cg_attn_partial_m: torch.Tensor | None = None
        self._cg_attn_partial_l: torch.Tensor | None = None
        self._cg_attn_out_buf: torch.Tensor | None = None
        self._cg_unary_buf: torch.Tensor | None = None
        self._cg_cand_buf: torch.Tensor | None = None
        self._cg_out_tokens: torch.Tensor | None = None
        self._cg_out_probs: torch.Tensor | None = None
        self._cg_out_sub_probs: torch.Tensor | None = None
        self._cg_packed_out: torch.Tensor | None = None
        self._cg_tree_tokens: torch.Tensor | None = None
        self._cg_tree_pos_off: torch.Tensor | None = None
        self._cg_tree_mask_bits: torch.Tensor | None = None
        self._cg_tree_parent: torch.Tensor | None = None

        eff_dev = torch.device(device) if device is not None else _module_device(embed_tokens)
        eff_dtype = dtype if dtype is not None else _module_dtype(embed_tokens, torch.float32)
        self._device = eff_dev
        self._dtype = eff_dtype

        self.to(device=eff_dev, dtype=eff_dtype)
        self._init_static_buffers(eff_dev, eff_dtype)

        self._cache_len: int = 0
        self._pending_target_hidden: list[torch.Tensor] = []
        self._direct_ctx_len: int = 0
        self._direct_tap_ptrs_key: tuple[int, ...] | None = None
        self._direct_tap_ptrs_buf: torch.Tensor | None = None
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0

    def _invalidate_propose_graph(self) -> None:
        self._propose_graph = None
        self._propose_graphs.clear()
        self._tree_graphs.clear()
        self._cg_pool = None
        self._cuda_graph_failed = False
        self._cg_state_i32 = None
        self._cg_anchor_buf = None
        self._cg_raw_ctx_buf = None
        self._direct_ctx_len = 0
        self._direct_tap_ptrs_key = None
        self._direct_tap_ptrs_buf = None
        self._cg_attn_partial_out = None
        self._cg_attn_partial_m = None
        self._cg_attn_partial_l = None
        self._cg_attn_out_buf = None
        self._cg_unary_buf = None
        self._cg_cand_buf = None
        self._cg_out_tokens = None
        self._cg_out_probs = None
        self._cg_out_sub_probs = None
        self._cg_packed_out = None
        self._cg_tree_tokens = None
        self._cg_tree_pos_off = None
        self._cg_tree_mask_bits = None
        self._cg_tree_parent = None

    def _init_static_buffers(self, device: torch.device, dtype: torch.dtype) -> None:
        self._invalidate_propose_graph()
        cos_t, sin_t = _build_rope_tables(
            head_dim=self.config.head_dim,
            max_seq_len=self._kv_capacity,
            rope_theta=self.config.rope_theta,
            device=device,
            rope_scaling=self.config.rope_scaling,
        )
        self.register_buffer("_cos_cache", cos_t.to(dtype=dtype), persistent=False)
        self.register_buffer("_sin_cache", sin_t.to(dtype=dtype), persistent=False)
        self.register_buffer(
            "_block_ids_buf",
            torch.full((1, self.block_size), self.mask_token_id, dtype=torch.long, device=device),
            persistent=False,
        )
        self._k_cache: list[torch.Tensor] = [
            torch.empty(
                (1, self.config.num_key_value_heads, self._kv_capacity, self.config.head_dim),
                device=device,
                dtype=dtype,
            )
            for _ in range(self.config.num_hidden_layers)
        ]
        self._v_cache: list[torch.Tensor] = [
            torch.empty(
                (1, self.config.num_key_value_heads, self._kv_capacity, self.config.head_dim),
                device=device,
                dtype=dtype,
            )
            for _ in range(self.config.num_hidden_layers)
        ]

    def _ensure_kv_device_dtype(self) -> None:
        w = self.hidden_norm.weight
        if w.device != self._device or w.dtype != self._dtype:
            self._device = w.device
            self._dtype = w.dtype
            self._init_static_buffers(w.device, w.dtype)
            q4_head = object.__getattribute__(self, "_draft_int4_lm_head")
            if isinstance(q4_head, (Int4MtpLinear, ScreenedInt4DraftHead)) and q4_head.qweight.device != w.device:
                moved = q4_head.to(device=w.device)
                if isinstance(moved, ScreenedInt4DraftHead):
                    moved._ensure_scratch(w.device, w.dtype)
                object.__setattr__(self, "_draft_int4_lm_head", moved)

    @torch.no_grad()
    def _build_draft_int4_lm_head(
        self, group_size: int = 128
    ) -> Int4MtpLinear | ScreenedInt4DraftHead | None:
        lm_head = self.lm_head_module
        if isinstance(lm_head, ScreenedInt4DraftHead):
            head = lm_head if lm_head.qweight.device == self._device else lm_head.to(device=self._device)
            object.__setattr__(self, "_draft_int4_lm_head", head)
            self._invalidate_propose_graph()
            return head
        if isinstance(lm_head, Int4MtpLinear):
            q4 = lm_head if lm_head.qweight.device == self._device else lm_head.to(device=self._device)
            svd_rank = _resolve_draft_head_svd_rank(q4.out_features, q4.in_features)
            if svd_rank > 0:
                head: Int4MtpLinear | ScreenedInt4DraftHead = ScreenedInt4DraftHead.from_int4_linear(
                    q4,
                    svd_rank=svd_rank,
                    screen_k=_resolve_draft_head_screen_k(q4.out_features),
                )
            else:
                eff_v = (
                    int(self.valid_vocab_size)
                    if (self.valid_vocab_size is not None and 0 < int(self.valid_vocab_size) <= q4.out_features)
                    else int(q4.out_features)
                )
                core_v = _resolve_draft_core_vocab_size(eff_v)
                head = (
                    q4.prune_core_vocab(  # type: ignore[attr-defined]
                        core_v,
                        extra_token_ids=self._special_token_ids,
                        max_vocab_size=eff_v,
                    )
                    if core_v > 0
                    else q4
                )
            object.__setattr__(self, "_draft_int4_lm_head", head)
            self._invalidate_propose_graph()
            return head
        w, b = _dense_lm_head_weight_bias_from(lm_head)
        if w is None:
            return None
        w_dev = w if w.device == self._device else w.to(device=self._device)
        b_dev = None if b is None else (b if b.device == self._device else b.to(device=self._device))
        svd_rank = _resolve_draft_head_svd_rank(int(w_dev.shape[0]), int(w_dev.shape[1]))
        if svd_rank > 0:
            head = ScreenedInt4DraftHead.from_weight(
                w_dev,
                b_dev,
                group_size=group_size,
                svd_rank=svd_rank,
                screen_k=_resolve_draft_head_screen_k(int(w_dev.shape[0])),
            )
        else:
            full_q4 = Int4MtpLinear.from_weight(w_dev, b_dev, group_size=group_size)
            eff_v = (
                int(self.valid_vocab_size)
                if (self.valid_vocab_size is not None and 0 < int(self.valid_vocab_size) <= full_q4.out_features)
                else int(full_q4.out_features)
            )
            core_v = _resolve_draft_core_vocab_size(eff_v)
            head = (
                full_q4.prune_core_vocab(  # type: ignore[attr-defined]
                    core_v,
                    extra_token_ids=self._special_token_ids,
                    max_vocab_size=eff_v,
                )
                if core_v > 0
                else full_q4
            )
        object.__setattr__(self, "_draft_int4_lm_head", head)
        self._invalidate_propose_graph()
        return head

    @torch.no_grad()
    def quantize_int4_(
        self,
        group_size: int = 128,
        quantize_lm_head: bool = True,
    ) -> HFDFlashDrafter:
        """Quantize DFlash backbone (with fused kv_proj_q4 and gate_up_q4) and attach _draft_int4_lm_head."""
        self._ensure_kv_device_dtype()
        self._invalidate_propose_graph()
        quantize_aux = os.environ.get("MATE_DFLASH_INT4_AUX", "0").strip() == "1"
        if isinstance(self.fc, nn.Linear):
            self.fc = Int4MtpLinear.from_weight(self.fc.weight, self.fc.bias, group_size=group_size)
        for layer in self.layers:
            assert isinstance(layer, Qwen3DFlashDecoderLayer)
            attn = layer.self_attn
            if isinstance(attn.q_proj, nn.Linear):
                attn.q_proj = Int4MtpLinear.from_weight(
                    attn.q_proj.weight, attn.q_proj.bias, group_size=group_size
                )
            if (
                isinstance(attn.k_proj, nn.Linear)
                and isinstance(attn.v_proj, nn.Linear)
                and attn.k_proj.in_features == attn.v_proj.in_features
                and attn.k_proj.out_features == attn._kv_out_dim
                and attn.v_proj.out_features == attn._kv_out_dim
                and attn.k_proj.weight.dtype == attn.v_proj.weight.dtype
                and attn.k_proj.weight.device == attn.v_proj.weight.device
                and (attn.k_proj.bias is None) == (attn.v_proj.bias is None)
            ):
                fused_w = torch.cat((attn.k_proj.weight, attn.v_proj.weight), dim=0)
                fused_b = (
                    torch.cat((attn.k_proj.bias, attn.v_proj.bias), dim=0)
                    if attn.k_proj.bias is not None and attn.v_proj.bias is not None
                    else None
                )
                attn.kv_proj_q4 = Int4MtpLinear.from_weight(
                    fused_w, fused_b, group_size=group_size
                )
                attn.k_proj = nn.Identity()
                attn.v_proj = nn.Identity()
            else:
                for pname in ("k_proj", "v_proj"):
                    sub = getattr(attn, pname)
                    if isinstance(sub, nn.Linear):
                        setattr(
                            attn,
                            pname,
                            Int4MtpLinear.from_weight(sub.weight, sub.bias, group_size=group_size),
                        )
            if isinstance(attn.o_proj, nn.Linear):
                attn.o_proj = Int4MtpLinear.from_weight(
                    attn.o_proj.weight, attn.o_proj.bias, group_size=group_size
                )
            layer.mlp.quantize_int4_(group_size=group_size)
            if quantize_aux:
                if (
                    layer.attention_conv is not None
                    and isinstance(layer.attention_conv.kernel_projection, nn.Linear)
                ):
                    kp = layer.attention_conv.kernel_projection
                    layer.attention_conv.kernel_projection = Int4MtpLinear.from_weight(
                        kp.weight, kp.bias, group_size=group_size
                    )
                if (
                    layer.mlp_conv is not None
                    and isinstance(layer.mlp_conv.kernel_projection, nn.Linear)
                ):
                    kp = layer.mlp_conv.kernel_projection
                    layer.mlp_conv.kernel_projection = Int4MtpLinear.from_weight(
                        kp.weight, kp.bias, group_size=group_size
                    )
        if (
            quantize_aux
            and self.candidate_selector is not None
            and isinstance(self.candidate_selector.hidden_projection, nn.Linear)
        ):
            hp = self.candidate_selector.hidden_projection
            self.candidate_selector.hidden_projection = Int4MtpLinear.from_weight(
                hp.weight, hp.bias, group_size=group_size
            )
        if quantize_lm_head:
            self._build_draft_int4_lm_head(group_size=group_size)
        self.quantized_int4 = True
        return self

    def _selector_eff_c(self) -> int:
        if self.candidate_selector is None:
            return 16
        cb_vocab = int(self.candidate_selector.predecessor_codebook.num_embeddings)
        lim = (
            min(cb_vocab, int(self.valid_vocab_size))
            if (self.valid_vocab_size is not None and self.valid_vocab_size > 0)
            else cb_vocab
        )
        return max(1, min(self.candidate_selector.top_k, lim))

    def _ensure_graph_buffers(self) -> None:
        dev = self._device
        dtype = self._dtype
        eff_c = self._selector_eff_c()
        if self._cg_state_i32 is not None and self._cg_state_i32.device == dev:
            return
        req_meta = DFLASH_ATTN_SPLITS * self.config.num_attention_heads * self.block_size
        self._cg_state_i32 = torch.zeros((2,), dtype=torch.int32, device=dev)
        self._cg_anchor_buf = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._cg_raw_ctx_buf = torch.zeros(
            (1, self.block_size, self._fc_in_dim), dtype=dtype, device=dev
        )
        self._cg_attn_partial_out = torch.empty(
            (req_meta * self.config.head_dim,), dtype=torch.float32, device=dev
        )
        self._cg_attn_partial_m = torch.empty((req_meta,), dtype=torch.float32, device=dev)
        self._cg_attn_partial_l = torch.empty((req_meta,), dtype=torch.float32, device=dev)
        self._cg_attn_out_buf = torch.empty(
            (1, self.block_size, self.config.num_attention_heads * self.config.head_dim),
            dtype=dtype,
            device=dev,
        )
        self._cg_unary_buf = torch.empty((self.block_size, eff_c), dtype=torch.float32, device=dev)
        self._cg_cand_buf = torch.empty((self.block_size, eff_c), dtype=torch.int64, device=dev)
        self._cg_out_tokens = torch.empty((self.block_size,), dtype=torch.int64, device=dev)
        self._cg_out_probs = torch.empty((self.block_size,), dtype=torch.float32, device=dev)
        self._cg_out_sub_probs = torch.empty((self.block_size, eff_c), dtype=torch.float32, device=dev)
        self._cg_packed_out = torch.empty((2, self.block_size), dtype=torch.float64, device=dev)
        self._cg_tree_tokens = torch.empty((16,), dtype=torch.int64, device=dev)
        self._cg_tree_pos_off = torch.empty((16,), dtype=torch.int32, device=dev)
        self._cg_tree_mask_bits = torch.empty((16,), dtype=torch.int32, device=dev)
        self._cg_tree_parent = torch.empty((16,), dtype=torch.int32, device=dev)
        if self.candidate_selector is not None:
            self.candidate_selector._ensure_scratch(dev, self.block_size, eff_c)

    def _run_static_backbone(self, k_eff: int) -> torch.Tensor:
        assert self._cg_state_i32 is not None
        assert self._cg_anchor_buf is not None
        assert self._cg_raw_ctx_buf is not None
        self._block_ids_buf.narrow(1, 0, 1).copy_(self._cg_anchor_buf.view(1, 1))
        target_ctx_pad = self.hidden_norm(self.fc(self._cg_raw_ctx_buf))
        h = _call_shared_embed(
            self.embed_tokens_module,
            self._block_ids_buf,
            device=self._device,
            dtype=self._dtype,
        )
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, Qwen3DFlashDecoderLayer)
            h = layer.forward_static(
                h,
                target_ctx_pad,
                cos_cache=self._cos_cache,
                sin_cache=self._sin_cache,
                k_cache=self._k_cache[idx],
                v_cache=self._v_cache[idx],
                state_i32=self._cg_state_i32,
                max_ctx=self.block_size,
                partial_out=self._cg_attn_partial_out,
                partial_m=self._cg_attn_partial_m,
                partial_l=self._cg_attn_partial_l,
                attn_out_buf=self._cg_attn_out_buf,
            )
        return self.norm(h[:, 1 : 1 + k_eff, :])

    def _run_static_propose_body(self, k_eff: int, temperature: float) -> int:
        assert self._cg_anchor_buf is not None
        assert self._cg_unary_buf is not None
        assert self._cg_cand_buf is not None
        assert self._cg_out_tokens is not None
        assert self._cg_out_probs is not None
        assert self._cg_out_sub_probs is not None
        assert self._cg_packed_out is not None

        h_out = self._run_static_backbone(k_eff)
        q4_head: Int4MtpLinear | None = object.__getattribute__(self, "_draft_int4_lm_head")

        if self.candidate_selector is not None:
            eff_c = int(self._cg_unary_buf.shape[1])
            unary_view = self._cg_unary_buf[:k_eff]
            cand_view = self._cg_cand_buf[:k_eff]
            if q4_head is not None and eff_c <= 16:
                q4_head.forward_topk(
                    h_out.reshape(k_eff, -1),
                    k=eff_c,
                    valid_vocab_size=self.valid_vocab_size,
                    softcap=self._final_logit_softcapping,
                    out_vals=unary_view,
                    out_idx=cand_view,
                )
            else:
                logits_3d = _call_shared_lm_head(
                    self.lm_head_module,
                    h_out,
                    softcap=self._final_logit_softcapping,
                )
                logits_2d = logits_3d[0]
                if self.valid_vocab_size is not None and 0 < int(self.valid_vocab_size) < int(logits_2d.shape[-1]):
                    logits_2d = logits_2d[:, : int(self.valid_vocab_size)]
                u_tmp, c_tmp = torch.topk(
                    logits_2d.to(torch.float32), eff_c, dim=-1, largest=True, sorted=True
                )
                unary_view.copy_(u_tmp)
                cand_view.copy_(c_tmp)

            self.candidate_selector.select_tensors(
                h_out,
                unary_view,
                cand_view,
                self._cg_anchor_buf,
                temperature=temperature,
                out_tokens=self._cg_out_tokens[:k_eff],
                out_probs=self._cg_out_probs[:k_eff],
                out_sub_probs=self._cg_out_sub_probs[:k_eff],
            )
            if temperature > 0.0:
                self._cg_packed_out[0, :k_eff].copy_(self._cg_out_tokens[:k_eff].to(torch.float64))
                self._cg_packed_out[1, :k_eff].copy_(self._cg_out_probs[:k_eff].to(torch.float64))
            return eff_c

        if q4_head is not None:
            q4_head.forward_argmax(
                h_out.reshape(k_eff, -1),
                valid_vocab_size=self.valid_vocab_size,
                softcap=self._final_logit_softcapping,
                out_tok=self._cg_out_tokens[:k_eff],
            )
        else:
            logits_2d = _call_shared_lm_head(
                self.lm_head_module,
                h_out,
                softcap=self._final_logit_softcapping,
            )[0]
            if self.valid_vocab_size is not None and 0 < int(self.valid_vocab_size) < int(logits_2d.shape[-1]):
                logits_2d = logits_2d[:, : int(self.valid_vocab_size)]
            torch.argmax(logits_2d, dim=-1, out=self._cg_out_tokens[:k_eff])
        return 0

    def _run_static_tree_body(self, k_eff: int, max_nodes: int, tree_temperature: float) -> None:
        assert self.candidate_selector is not None
        assert self._cg_anchor_buf is not None
        assert self._cg_unary_buf is not None
        assert self._cg_cand_buf is not None
        assert self._cg_tree_tokens is not None
        assert self._cg_tree_pos_off is not None
        assert self._cg_tree_mask_bits is not None
        assert self._cg_tree_parent is not None

        h_out = self._run_static_backbone(k_eff)
        q4_head: Int4MtpLinear | None = object.__getattribute__(self, "_draft_int4_lm_head")
        eff_c = int(self._cg_unary_buf.shape[1])
        unary_view = self._cg_unary_buf[:k_eff]
        cand_view = self._cg_cand_buf[:k_eff]
        if q4_head is not None and eff_c <= 16:
            q4_head.forward_topk(
                h_out.reshape(k_eff, -1),
                k=eff_c,
                valid_vocab_size=self.valid_vocab_size,
                softcap=self._final_logit_softcapping,
                out_vals=unary_view,
                out_idx=cand_view,
            )
        else:
            logits_3d = _call_shared_lm_head(
                self.lm_head_module,
                h_out,
                softcap=self._final_logit_softcapping,
            )
            logits_2d = logits_3d[0]
            if self.valid_vocab_size is not None and 0 < int(self.valid_vocab_size) < int(logits_2d.shape[-1]):
                logits_2d = logits_2d[:, : int(self.valid_vocab_size)]
            u_tmp, c_tmp = torch.topk(
                logits_2d.to(torch.float32), eff_c, dim=-1, largest=True, sorted=True
            )
            unary_view.copy_(u_tmp)
            cand_view.copy_(c_tmp)

        self.candidate_selector.select_tree_tensors(
            h_out,
            unary_view,
            cand_view,
            self._cg_anchor_buf,
            tree_temperature=tree_temperature,
            max_nodes=max_nodes,
            out_tokens=self._cg_tree_tokens[:max_nodes],
            out_parent_idx=self._cg_tree_parent[:max_nodes],
            out_pos_offsets=self._cg_tree_pos_off[:max_nodes],
            out_mask_bits=self._cg_tree_mask_bits[:max_nodes],
        )

    def _can_use_propose_graph(self, ctx_len: int, cache_len: int, temperature: float, rng: torch.Generator | None) -> bool:
        if self._device.type != "cuda" or not torch.cuda.is_available() or self._cuda_graph_failed:
            return False
        if os.environ.get("MATE_DRAFTER_CUDA_GRAPH", "1").strip() == "0":
            return False
        if rng is not None or self.block_size > 16:
            return False
        if not (0 <= ctx_len <= self.block_size):
            return False
        if cache_len + ctx_len + self.block_size > self._kv_capacity:
            return False
        if self.candidate_selector is None and temperature > 0.0:
            return False
        if _module_device(self.embed_tokens_module) != self._device:
            return False
        q4_head: Int4MtpLinear | None = object.__getattribute__(self, "_draft_int4_lm_head")
        if q4_head is not None:
            return q4_head.qweight.device == self._device
        return _module_device(self.lm_head_module) == self._device

    def _capture_propose_graph(
        self,
        k_eff: int,
        temperature: float,
        cache_len: int,
        ctx_len: int,
    ) -> Any:
        key = (int(k_eff), 0.0 if temperature <= 0.0 else float(temperature))
        self._ensure_graph_buffers()
        dev = self._device
        span_end = cache_len + ctx_len + self.block_size
        saved_kv = [
            (
                kc[:, :, cache_len:span_end, :].clone(),
                vc[:, :, cache_len:span_end, :].clone(),
            )
            for kc, vc in zip(self._k_cache, self._v_cache)
        ]
        saved_step: int | None = None
        if self.candidate_selector is not None and self.candidate_selector._step_counter is not None:
            saved_step = int(self.candidate_selector._step_counter[0].item())

        try:
            if self._cg_pool is None:
                self._cg_pool = torch.cuda.graph_pool_handle()
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._run_static_propose_body(k_eff, temperature)
            torch.cuda.current_stream(device=dev).wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._cg_pool):
                self._run_static_propose_body(k_eff, temperature)

            for (kc, vc), (ks, vs) in zip(zip(self._k_cache, self._v_cache), saved_kv):
                kc[:, :, cache_len:span_end, :].copy_(ks)
                vc[:, :, cache_len:span_end, :].copy_(vs)
            if saved_step is not None and self.candidate_selector is not None and self.candidate_selector._step_counter is not None:
                self.candidate_selector._step_counter.fill_(saved_step)

            self._propose_graphs[key] = graph
            self._propose_graph = graph
            return graph
        except (RuntimeError, TypeError, ValueError, AttributeError):
            for (kc, vc), (ks, vs) in zip(zip(self._k_cache, self._v_cache), saved_kv):
                kc[:, :, cache_len:span_end, :].copy_(ks)
                vc[:, :, cache_len:span_end, :].copy_(vs)
            if saved_step is not None and self.candidate_selector is not None and self.candidate_selector._step_counter is not None:
                self.candidate_selector._step_counter.fill_(saved_step)
            self._invalidate_propose_graph()
            self._cuda_graph_failed = True
            return None

    def _capture_tree_graph(
        self,
        k_eff: int,
        max_nodes: int,
        tree_temperature: float,
        cache_len: int,
        ctx_len: int,
    ) -> Any:
        key = (int(k_eff), int(max_nodes), round(float(tree_temperature), 4))
        self._ensure_graph_buffers()
        dev = self._device
        span_end = cache_len + ctx_len + self.block_size
        saved_kv = [
            (
                kc[:, :, cache_len:span_end, :].clone(),
                vc[:, :, cache_len:span_end, :].clone(),
            )
            for kc, vc in zip(self._k_cache, self._v_cache)
        ]
        try:
            if self._cg_pool is None:
                self._cg_pool = torch.cuda.graph_pool_handle()
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._run_static_tree_body(k_eff, max_nodes, tree_temperature)
            torch.cuda.current_stream(device=dev).wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._cg_pool):
                self._run_static_tree_body(k_eff, max_nodes, tree_temperature)

            for (kc, vc), (ks, vs) in zip(zip(self._k_cache, self._v_cache), saved_kv):
                kc[:, :, cache_len:span_end, :].copy_(ks)
                vc[:, :, cache_len:span_end, :].copy_(vs)

            self._tree_graphs[key] = graph
            return graph
        except (RuntimeError, TypeError, ValueError, AttributeError):
            for (kc, vc), (ks, vs) in zip(zip(self._k_cache, self._v_cache), saved_kv):
                kc[:, :, cache_len:span_end, :].copy_(ks)
                vc[:, :, cache_len:span_end, :].copy_(vs)
            self._invalidate_propose_graph()
            self._cuda_graph_failed = True
            return None

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(self.config.target_layer_ids)

    @property
    def embed_tokens_module(self) -> nn.Module | torch.Tensor:
        return object.__getattribute__(self, "_shared_embed_tokens")

    @property
    def lm_head_module(self) -> nn.Module | torch.Tensor:
        return object.__getattribute__(self, "_shared_lm_head")

    @property
    def cache_len(self) -> int:
        return self._cache_len

    @property
    def pending_len(self) -> int:
        return self._direct_ctx_len + sum(int(t.shape[1]) for t in self._pending_target_hidden)

    @property
    def seq_len(self) -> int:
        return self._cache_len + self.pending_len

    def reset(self) -> None:
        self._cache_len = 0
        self._pending_target_hidden.clear()
        self._direct_ctx_len = 0
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        if target <= self._cache_len:
            self._cache_len = target
            self._pending_target_hidden.clear()
            self._direct_ctx_len = 0
            return
        keep_pending = target - self._cache_len
        if keep_pending >= self.pending_len:
            return
        if self._direct_ctx_len > 0:
            if keep_pending <= self._direct_ctx_len:
                self._direct_ctx_len = keep_pending
                self._pending_target_hidden.clear()
                return
            keep_pending -= self._direct_ctx_len
        trimmed: list[torch.Tensor] = []
        rem = keep_pending
        for ch in self._pending_target_hidden:
            if rem <= 0:
                break
            cl = int(ch.shape[1])
            if cl <= rem:
                trimmed.append(ch)
                rem -= cl
            else:
                trimmed.append(ch[:, :rem, :])
                rem = 0
        self._pending_target_hidden = trimmed

    def _flush_direct_ctx_to_pending(self) -> None:
        if self._direct_ctx_len > 0:
            assert self._cg_raw_ctx_buf is not None
            self._pending_target_hidden.insert(
                0, self._cg_raw_ctx_buf[:, : self._direct_ctx_len, :].clone()
            )
            self._direct_ctx_len = 0

    def observe_target_features(self, layer_taps: Any) -> None:
        self._ensure_kv_device_dtype()
        cat = _concat_target_features(
            layer_taps,
            self.config.target_layer_ids,
            expected_dim=self._fc_in_dim,
            device=self._device,
            dtype=self._dtype,
        )
        if cat is not None and int(cat.shape[1]) > 0:
            self._flush_direct_ctx_to_pending()
            self._pending_target_hidden.append(cat)

    def commit_direct_ctx_len(self, n_keep: int) -> None:
        """Advance _direct_ctx_len after a deferred GPU-direct observe_direct_from_taps call."""
        self._direct_ctx_len += max(0, int(n_keep))

    @torch.no_grad()
    def observe_direct_from_taps(
        self,
        layer_taps: Sequence[torch.Tensor],
        path_idx_dev: torch.Tensor,
        n_keep: int,
        *,
        n_keep_dev: torch.Tensor | None = None,
        defer_ctx_len_update: bool = False,
    ) -> bool:
        """Gather target layer taps directly into _cg_raw_ctx_buf in a single launch."""
        k = int(n_keep)
        if k <= 0:
            return True
        if self._pending_target_hidden:
            return False
        if self._direct_ctx_len + k > self.block_size:
            return False
        self._ensure_kv_device_dtype()
        n_taps = len(layer_taps)
        if n_taps <= 0 or n_taps != len(self.config.target_layer_ids):
            return False
        dev = self._device
        dtype = self._dtype
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        t0 = layer_taps[0]
        if t0.ndim != 3 or int(t0.shape[0]) != 1:
            return False
        h_dim = int(t0.shape[2])
        if n_taps * h_dim != self._fc_in_dim:
            return False
        for tap in layer_taps:
            if (
                tap.device != dev
                or tap.dtype != dtype
                or not tap.is_contiguous()
                or tap.ndim != 3
                or int(tap.shape[0]) != 1
                or int(tap.shape[2]) != h_dim
            ):
                return False

        self._ensure_graph_buffers()
        assert self._cg_raw_ctx_buf is not None
        if self._direct_ctx_len == 0:
            dst_buf = self._cg_raw_ctx_buf
        else:
            dst_buf = self._cg_raw_ctx_buf[:, self._direct_ctx_len : self._direct_ctx_len + k, :]

        tap_ptrs_i64: torch.Tensor | None = None
        if dev.type == "cuda":
            ptr_key = tuple(int(t.data_ptr()) for t in layer_taps)
            if (
                self._direct_tap_ptrs_buf is not None
                and self._direct_tap_ptrs_key == ptr_key
                and self._direct_tap_ptrs_buf.device == dev
            ):
                tap_ptrs_i64 = self._direct_tap_ptrs_buf
            else:
                tap_ptrs_i64 = torch.tensor(ptr_key, dtype=torch.int64, device=dev)
                self._direct_tap_ptrs_key = ptr_key
                self._direct_tap_ptrs_buf = tap_ptrs_i64

        gather_layer_taps(
            layer_taps,
            path_idx_dev,
            k,
            dst_buf,
            tap_ptrs_i64=tap_ptrs_i64,
            n_keep_dev=n_keep_dev,
        )
        if n_keep_dev is None:
            self._direct_ctx_len += k
        elif not defer_ctx_len_update:
            self._direct_ctx_len += max(0, min(k, int(n_keep_dev.view(-1)[0].item())))
        return True

    def ingest_target_features(self, target_features: Any) -> None:
        self.observe_target_features(target_features)

    def observe_tokens(
        self,
        tokens: Sequence[int],
        target_features: Any = None,
    ) -> None:
        del tokens
        if target_features is not None:
            self.observe_target_features(target_features)

    def on_accept(self, n_accepted: int, *, new_seq_len: int | None = None) -> None:
        n_acc = max(0, int(n_accepted))
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)
        if new_seq_len is not None:
            self.crop(new_seq_len)

    @torch.no_grad()
    def propose(
        self,
        last_token: int,
        max_k: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        self._ensure_kv_device_dtype()
        k_eff = min(self.block_size - 1, int(max_k))
        if k_eff <= 0:
            self._last_proposed_k = 0
            return [], [], []

        direct_in_buf = False
        if self._direct_ctx_len > 0 and not self._pending_target_hidden:
            raw_ctx: torch.Tensor | None = None
            ctx_len = self._direct_ctx_len
            direct_in_buf = True
        elif self._pending_target_hidden:
            if self._direct_ctx_len > 0:
                self._flush_direct_ctx_to_pending()
            raw_ctx = (
                self._pending_target_hidden[0]
                if len(self._pending_target_hidden) == 1
                else torch.cat(self._pending_target_hidden, dim=1)
            )
            ctx_len = int(raw_ctx.shape[1])
        else:
            raw_ctx = None
            ctx_len = 0

        cache_len = self._cache_len
        start = cache_len + ctx_len
        if start > self.max_seq_len:
            overflow = start - self.max_seq_len
            if direct_in_buf and ctx_len > overflow:
                ctx_len -= overflow
                start = cache_len + ctx_len
            elif raw_ctx is not None and ctx_len > overflow:
                raw_ctx = raw_ctx[:, : ctx_len - overflow, :]
                ctx_len = int(raw_ctx.shape[1])
                start = cache_len + ctx_len
            else:
                self._pending_target_hidden.clear()
                self._direct_ctx_len = 0
                self._last_proposed_k = 0
                return [], [], []

        saved_direct_buf = self._cg_raw_ctx_buf if direct_in_buf else None

        if self._can_use_propose_graph(ctx_len, cache_len, temperature, rng):
            self._ensure_graph_buffers()
            assert self._cg_state_i32 is not None
            assert self._cg_anchor_buf is not None
            assert self._cg_raw_ctx_buf is not None
            nb_copy = self._device.type == "cuda"
            self._cg_state_cpu[0] = int(cache_len)
            self._cg_state_cpu[1] = int(ctx_len)
            self._cg_state_i32.copy_(self._cg_state_cpu, non_blocking=nb_copy)
            self._cg_anchor_cpu[0] = int(last_token)
            self._cg_anchor_buf.copy_(self._cg_anchor_cpu, non_blocking=nb_copy)
            if not direct_in_buf and raw_ctx is not None and ctx_len > 0:
                self._cg_raw_ctx_buf[:, :ctx_len, :].copy_(raw_ctx)

            key = (int(k_eff), 0.0 if temperature <= 0.0 else float(temperature))
            graph = self._propose_graphs.get(key)
            if graph is None:
                graph = self._capture_propose_graph(k_eff, temperature, cache_len, ctx_len)
            else:
                self._propose_graph = graph

            if graph is not None:
                assert self._cg_out_tokens is not None
                assert self._cg_out_sub_probs is not None
                assert self._cg_cand_buf is not None
                assert self._cg_packed_out is not None
                graph.replay()
                self._pending_target_hidden.clear()
                self._direct_ctx_len = 0
                self._cache_len = start

                if self.candidate_selector is None or temperature <= 0.0:
                    draft_tokens = [int(t) for t in self._cg_out_tokens[:k_eff].tolist()]
                    draft_dists = [
                        _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
                        for t in draft_tokens
                    ]
                    confidences = [1.0] * k_eff
                else:
                    packed_rows = self._cg_packed_out[:, :k_eff].tolist()
                    draft_tokens = [int(t) for t in packed_rows[0]]
                    confidences = [float(p) for p in packed_rows[1]]
                    sub_saved = self._cg_out_sub_probs[:k_eff].clone()
                    cand_saved = self._cg_cand_buf[:k_eff].clone()
                    draft_dists = [
                        _DraftDistribution(
                            token_id=draft_tokens[pos],
                            prob_of_token=confidences[pos],
                            sub_probs=sub_saved[pos],
                            top_token_ids=cand_saved[pos],
                            is_point_mass=False,
                        )
                        for pos in range(k_eff)
                    ]
                self._last_proposed_k = len(draft_tokens)
                return draft_tokens, draft_dists, confidences

        if direct_in_buf and ctx_len > 0:
            assert saved_direct_buf is not None
            raw_ctx = saved_direct_buf[:, :ctx_len, :]

        target_ctx: torch.Tensor | None = None
        if raw_ctx is not None and ctx_len > 0:
            target_ctx = self.hidden_norm(self.fc(raw_ctx))

        self._block_ids_buf.narrow(1, 0, 1).fill_(int(last_token))
        h = _call_shared_embed(
            self.embed_tokens_module,
            self._block_ids_buf,
            device=self._device,
            dtype=self._dtype,
        )

        end_pos = start + self.block_size
        cos_k = self._cos_cache[cache_len:end_pos].view(1, 1, ctx_len + self.block_size, self.config.head_dim)
        sin_k = self._sin_cache[cache_len:end_pos].view(1, 1, ctx_len + self.block_size, self.config.head_dim)
        if cos_k.dtype != h.dtype:
            cos_k = cos_k.to(h.dtype)
            sin_k = sin_k.to(h.dtype)
        cos_q = cos_k[:, :, ctx_len:, :]
        sin_q = sin_k[:, :, ctx_len:, :]

        for idx, layer in enumerate(self.layers):
            h = layer(
                h,
                target_ctx,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                k_cache=self._k_cache[idx],
                v_cache=self._v_cache[idx],
                cache_len=cache_len,
            )

        self._pending_target_hidden.clear()
        self._direct_ctx_len = 0
        self._cache_len = start

        h_out = self.norm(h[:, 1 : 1 + k_eff, :])
        q4_head: Int4MtpLinear | None = object.__getattribute__(self, "_draft_int4_lm_head")
        if q4_head is not None and self.candidate_selector is not None and self._selector_eff_c() <= 16 and k_eff <= 16:
            eff_c = self._selector_eff_c()
            unary_2d, cand_2d = q4_head.forward_topk(
                h_out.reshape(k_eff, -1),
                k=eff_c,
                valid_vocab_size=self.valid_vocab_size,
                softcap=self._final_logit_softcapping,
            )
            draft_tokens, draft_dists, confidences = self.candidate_selector.select_from_topk(
                h_out,
                unary_2d.unsqueeze(0),
                cand_2d.unsqueeze(0),
                last_token,
                temperature=temperature,
                rng=rng,
            )
        elif q4_head is not None and self.candidate_selector is None and temperature <= 0.0 and k_eff <= 16:
            tok_t = q4_head.forward_argmax(
                h_out.reshape(k_eff, -1),
                valid_vocab_size=self.valid_vocab_size,
                softcap=self._final_logit_softcapping,
            )
            draft_tokens = [int(t) for t in tok_t.tolist()]
            draft_dists = [
                _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
                for t in draft_tokens
            ]
            confidences = [1.0] * k_eff
        else:
            draft_logits_3d = _call_shared_lm_head(
                self.lm_head_module,
                h_out,
                softcap=self._final_logit_softcapping,
            )
            if self.candidate_selector is not None:
                draft_tokens, draft_dists, confidences = self.candidate_selector.select(
                    h_out,
                    draft_logits_3d,
                    last_token,
                    temperature=temperature,
                    valid_vocab_size=self.valid_vocab_size,
                    rng=rng,
                )
            else:
                draft_tokens, draft_dists, confidences = _sample_batch_tokens_and_dists(
                    draft_logits_3d[0],
                    temperature=temperature,
                    top_p=top_p,
                    valid_vocab_size=self.valid_vocab_size,
                    rng=rng,
                )

        self._last_proposed_k = len(draft_tokens)
        return draft_tokens, draft_dists, confidences

    @torch.no_grad()
    def propose_tree_gpu(
        self,
        last_token: int,
        *,
        max_nodes: int = 16,
        tree_temperature: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Zero-host-sync GPU verify tree proposal returning (tokens, pos_offsets, mask_bits, parent_idx)."""
        if self.candidate_selector is None:
            return None
        self._ensure_kv_device_dtype()
        n_nodes = min(16, max(2, int(max_nodes)))
        k_eff = min(self.block_size - 1, n_nodes - 1)
        if k_eff <= 0:
            self._last_proposed_k = 0
            return None
        eff_temp = (
            float(tree_temperature)
            if tree_temperature is not None
            else float(os.environ.get("MATE_DFLASH2_TREE_TEMP", "1.0"))
        )

        direct_in_buf = False
        if self._direct_ctx_len > 0 and not self._pending_target_hidden:
            raw_ctx: torch.Tensor | None = None
            ctx_len = self._direct_ctx_len
            direct_in_buf = True
        elif self._pending_target_hidden:
            if self._direct_ctx_len > 0:
                self._flush_direct_ctx_to_pending()
            raw_ctx = (
                self._pending_target_hidden[0]
                if len(self._pending_target_hidden) == 1
                else torch.cat(self._pending_target_hidden, dim=1)
            )
            ctx_len = int(raw_ctx.shape[1])
        else:
            raw_ctx = None
            ctx_len = 0

        cache_len = self._cache_len
        start = cache_len + ctx_len
        if start > self.max_seq_len:
            overflow = start - self.max_seq_len
            if direct_in_buf and ctx_len > overflow:
                ctx_len -= overflow
                start = cache_len + ctx_len
            elif raw_ctx is not None and ctx_len > overflow:
                raw_ctx = raw_ctx[:, : ctx_len - overflow, :]
                ctx_len = int(raw_ctx.shape[1])
                start = cache_len + ctx_len
            else:
                self._pending_target_hidden.clear()
                self._direct_ctx_len = 0
                self._last_proposed_k = 0
                return None

        self._ensure_graph_buffers()
        assert self._cg_anchor_buf is not None
        assert self._cg_tree_tokens is not None
        assert self._cg_tree_pos_off is not None
        assert self._cg_tree_mask_bits is not None
        assert self._cg_tree_parent is not None
        nb_copy = self._device.type == "cuda"
        saved_direct_buf = self._cg_raw_ctx_buf if direct_in_buf else None

        if self._can_use_propose_graph(ctx_len, cache_len, 0.0, None):
            assert self._cg_state_i32 is not None
            assert self._cg_raw_ctx_buf is not None
            self._cg_state_cpu[0] = int(cache_len)
            self._cg_state_cpu[1] = int(ctx_len)
            self._cg_state_i32.copy_(self._cg_state_cpu, non_blocking=nb_copy)
            self._cg_anchor_cpu[0] = int(last_token)
            self._cg_anchor_buf.copy_(self._cg_anchor_cpu, non_blocking=nb_copy)
            if not direct_in_buf and raw_ctx is not None and ctx_len > 0:
                self._cg_raw_ctx_buf[:, :ctx_len, :].copy_(raw_ctx)

            key = (int(k_eff), int(n_nodes), round(eff_temp, 4))
            graph = self._tree_graphs.get(key)
            if graph is None:
                graph = self._capture_tree_graph(k_eff, n_nodes, eff_temp, cache_len, ctx_len)
            if graph is not None:
                graph.replay()
                self._pending_target_hidden.clear()
                self._direct_ctx_len = 0
                self._cache_len = start
                self._last_proposed_k = k_eff
                return (
                    self._cg_tree_tokens[:n_nodes],
                    self._cg_tree_pos_off[:n_nodes],
                    self._cg_tree_mask_bits[:n_nodes],
                    self._cg_tree_parent[:n_nodes],
                )
            self._ensure_graph_buffers()
            assert self._cg_anchor_buf is not None
            assert self._cg_tree_tokens is not None
            assert self._cg_tree_pos_off is not None
            assert self._cg_tree_mask_bits is not None
            assert self._cg_tree_parent is not None

        if direct_in_buf and ctx_len > 0:
            assert saved_direct_buf is not None
            raw_ctx = saved_direct_buf[:, :ctx_len, :]

        target_ctx: torch.Tensor | None = None
        if raw_ctx is not None and ctx_len > 0:
            target_ctx = self.hidden_norm(self.fc(raw_ctx))

        self._cg_anchor_cpu[0] = int(last_token)
        self._cg_anchor_buf.copy_(self._cg_anchor_cpu, non_blocking=nb_copy)
        self._block_ids_buf.narrow(1, 0, 1).copy_(self._cg_anchor_buf.view(1, 1))
        h = _call_shared_embed(
            self.embed_tokens_module,
            self._block_ids_buf,
            device=self._device,
            dtype=self._dtype,
        )

        end_pos = start + self.block_size
        cos_k = self._cos_cache[cache_len:end_pos].view(1, 1, ctx_len + self.block_size, self.config.head_dim)
        sin_k = self._sin_cache[cache_len:end_pos].view(1, 1, ctx_len + self.block_size, self.config.head_dim)
        if cos_k.dtype != h.dtype:
            cos_k = cos_k.to(h.dtype)
            sin_k = sin_k.to(h.dtype)
        cos_q = cos_k[:, :, ctx_len:, :]
        sin_q = sin_k[:, :, ctx_len:, :]

        for idx, layer in enumerate(self.layers):
            h = layer(
                h,
                target_ctx,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                k_cache=self._k_cache[idx],
                v_cache=self._v_cache[idx],
                cache_len=cache_len,
            )

        self._pending_target_hidden.clear()
        self._direct_ctx_len = 0
        self._cache_len = start

        h_out = self.norm(h[:, 1 : 1 + k_eff, :])
        q4_head: Int4MtpLinear | None = object.__getattribute__(self, "_draft_int4_lm_head")
        eff_c = self._selector_eff_c()
        if q4_head is not None and eff_c <= 16 and k_eff <= 16:
            unary_2d, cand_2d = q4_head.forward_topk(
                h_out.reshape(k_eff, -1),
                k=eff_c,
                valid_vocab_size=self.valid_vocab_size,
                softcap=self._final_logit_softcapping,
            )
        else:
            logits_2d = _call_shared_lm_head(
                self.lm_head_module,
                h_out,
                softcap=self._final_logit_softcapping,
            )[0]
            if self.valid_vocab_size is not None and 0 < int(self.valid_vocab_size) < int(logits_2d.shape[-1]):
                logits_2d = logits_2d[:, : int(self.valid_vocab_size)]
            unary_2d, cand_2d = torch.topk(
                logits_2d.to(torch.float32), eff_c, dim=-1, largest=True, sorted=True
            )

        self.candidate_selector.select_tree_tensors(
            h_out,
            unary_2d,
            cand_2d,
            self._cg_anchor_buf,
            tree_temperature=eff_temp,
            max_nodes=n_nodes,
            out_tokens=self._cg_tree_tokens[:n_nodes],
            out_parent_idx=self._cg_tree_parent[:n_nodes],
            out_pos_offsets=self._cg_tree_pos_off[:n_nodes],
            out_mask_bits=self._cg_tree_mask_bits[:n_nodes],
        )
        self._last_proposed_k = k_eff
        return (
            self._cg_tree_tokens[:n_nodes],
            self._cg_tree_pos_off[:n_nodes],
            self._cg_tree_mask_bits[:n_nodes],
            self._cg_tree_parent[:n_nodes],
        )

    @torch.no_grad()
    def propose_tree(
        self,
        last_token: int,
        *,
        max_nodes: int = 16,
        tree_temperature: float | None = None,
    ) -> SpeculativeTree | None:
        gpu_tree = self.propose_tree_gpu(
            last_token, max_nodes=max_nodes, tree_temperature=tree_temperature
        )
        if gpu_tree is None:
            return None
        tok_t, pos_t, _, par_t = gpu_tree
        toks = [int(x) for x in tok_t.detach().cpu().tolist()]
        parents = [int(x) for x in par_t.detach().cpu().tolist()]
        depths = [int(x) for x in pos_t.detach().cpu().tolist()]
        n = len(toks)
        children: list[list[int]] = [[] for _ in range(n)]
        for idx in range(1, n):
            p = parents[idx]
            if 0 <= p < n:
                children[p].append(idx)
        anc, sanc = _build_tree_ancestor_masks(parents, device=self._device)
        dists: list[_DraftDistribution | None] = [None] + [
            _DraftDistribution(token_id=toks[i], prob_of_token=1.0, is_point_mass=True)
            for i in range(1, n)
        ]
        return SpeculativeTree(
            token_ids=toks,
            parent_indices=parents,
            depths=depths,
            scores=[0.0] * n,
            children=children,
            ancestor_mask=anc,
            strict_ancestor_mask=sanc,
            node_dists=dists,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path,
        target_runner: Any,
        *,
        draft_bits: int | None = None,
        max_seq_len: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> HFDFlashDrafter:
        raw_cfg = _read_config_json(repo_or_path)
        raw_sd = _load_weights_dict(repo_or_path)

        cleaned: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            nk = k
            for prefix in ("draft_model.", "model."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix) :]
                    break
            if nk in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
                nk = f"{nk}.weight"
            cleaned[nk] = v

        has_norm = "norm.weight" in cleaned
        has_qk_norm = any(k.endswith((".q_norm.weight", ".k_norm.weight")) for k in cleaned)
        has_attn_bias = any(k.endswith(".q_proj.bias") for k in cleaned)

        cfg = DFlashHFConfig.from_dict(
            raw_cfg,
            num_target_layers=_infer_target_num_layers(target_runner),
            target_hidden_size=_infer_target_hidden_size(target_runner),
            vocab_size=_infer_target_vocab_size(target_runner),
        )
        cfg.has_final_norm = has_norm
        cfg.qk_norm = has_qk_norm
        cfg.attention_bias = has_attn_bias

        if "fc.weight" in cleaned and cleaned["fc.weight"].ndim == 2:
            in_dim = int(cleaned["fc.weight"].shape[1])
            t_h = cfg.target_hidden_size or cfg.hidden_size
            if in_dim != len(cfg.target_layer_ids) * t_h and t_h > 0 and in_dim % t_h == 0:
                n_taps = in_dim // t_h
                n_tgt = _infer_target_num_layers(target_runner) or 36
                cfg.target_layer_ids = tuple(build_target_layer_ids(n_tgt, n_taps))

        embed, lm_head = _resolve_target_embed_and_head(target_runner)
        if embed is None or lm_head is None:
            raise ValueError("HFDFlashDrafter requires target_runner with embed_tokens and lm_head")

        eff_dev, eff_dtype = _infer_runner_device_dtype(target_runner, device, dtype)
        eff_max_seq = (
            int(max_seq_len)
            if max_seq_len is not None
            else int(getattr(target_runner, "max_seq_len", 4096))
        )
        softcap = getattr(target_runner, "_final_logit_softcapping", None)

        raw_bytes = sum(v.numel() * v.element_size() for v in cleaned.values())
        use_auto_int4 = (
            draft_bits is None
            and eff_dev.type == "cuda"
            and _drafter_int4_enabled()
            and (raw_bytes + _lm_head_bytes(lm_head)) >= 256 * 1024 * 1024
        )
        init_dev = torch.device("cpu") if use_auto_int4 else eff_dev

        special_ids = _collect_special_token_ids(target_runner, cfg)
        drafter = cls(
            cfg,
            embed_tokens=embed,
            lm_head=lm_head,
            max_seq_len=eff_max_seq,
            device=init_dev,
            dtype=eff_dtype,
            final_logit_softcapping=softcap,
            valid_vocab_size=cfg.vocab_size,
            special_token_ids=special_ids,
        )
        drafter.load_state_dict(cleaned, strict=False)
        del cleaned, raw_sd
        if use_auto_int4:
            # Quantize 3.5 GB backbone on CPU (~0.89 GB INT4) before moving to CUDA,
            # then quantize the shared lm_head in 8192-row chunks directly on CUDA.
            drafter.quantize_int4_(group_size=128, quantize_lm_head=False)
            drafter.to(device=eff_dev)
            drafter._ensure_kv_device_dtype()
            drafter._build_draft_int4_lm_head(group_size=128)
        elif draft_bits is not None:
            _maybe_quantize_drafter(drafter, draft_bits)
            if (
                eff_dev.type == "cuda"
                and _drafter_int4_enabled()
                and int(draft_bits) in (2, 3, 4)
                and _lm_head_bytes(lm_head) >= 64 * 1024 * 1024
            ):
                drafter._build_draft_int4_lm_head(group_size=128)
        return drafter.eval()


@dataclass(slots=True)
class Eagle3HFConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    target_vocab_size: int = 151936
    draft_vocab_size: int = 32000
    target_hidden_size: int | None = None
    norm_before_residual: bool = False
    target_layer_ids: tuple[int, ...] = (1, 17, 32)
    attention_bias: bool = False
    qk_norm: bool = False
    has_fc_norm: bool = False
    rope_scaling: dict[str, Any] | None = None

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        num_target_layers: int | None = None,
        target_hidden_size: int | None = None,
        target_vocab_size: int | None = None,
    ) -> Eagle3HFConfig:
        is_speculators = (
            "transformer_layer_config" in raw
            or str(raw.get("speculators_model_type", "")).lower() in ("eagle3", "eagle-3")
        )
        base: dict[str, Any] = {}
        tlc = raw.get("transformer_layer_config")
        if isinstance(tlc, Mapping):
            base.update(tlc)
        base.update(raw)
        eagle_sub = raw.get("eagle_config")
        if not isinstance(eagle_sub, Mapping):
            eagle_sub = {}

        hidden_size = int(base["hidden_size"])
        intermediate_size = int(base["intermediate_size"])
        num_attention_heads = int(base["num_attention_heads"])
        num_key_value_heads = int(base.get("num_key_value_heads", num_attention_heads))
        head_dim = int(base.get("head_dim", hidden_size // num_attention_heads))
        rms_norm_eps = float(base.get("rms_norm_eps", 1e-6))
        rope_theta = _extract_rope_theta(base, default=1000000.0)
        max_pos = int(base.get("max_position_embeddings", 32768))

        eff_t_vocab = target_vocab_size
        if eff_t_vocab is None:
            raw_v = base.get("target_vocab_size", base.get("vocab_size"))
            eff_t_vocab = int(raw_v) if raw_v is not None else 151936

        raw_d_vocab = eagle_sub.get("draft_vocab_size", base.get("draft_vocab_size", eff_t_vocab))
        draft_vocab_size = int(raw_d_vocab)

        eff_t_hidden = target_hidden_size
        if eff_t_hidden is None and base.get("target_hidden_size") is not None:
            eff_t_hidden = int(base["target_hidden_size"])
        if eff_t_hidden is None:
            eff_t_hidden = hidden_size

        if "norm_before_residual" in base:
            norm_before_residual = bool(base["norm_before_residual"])
        else:
            norm_before_residual = bool(is_speculators)

        raw_aux_taps = (
            eagle_sub.get("eagle_aux_hidden_state_layer_ids")
            or base.get("eagle_aux_hidden_state_layer_ids")
            or base.get("aux_hidden_state_layer_ids")
        )
        raw_taps = base.get("target_layer_ids")
        taps_one_based = False
        if raw_aux_taps is not None:
            raw_taps = raw_aux_taps
            taps_one_based = True
        if raw_taps is None:
            spec_cfg = raw.get("speculators_config")
            if isinstance(spec_cfg, Mapping):
                ver_cfg = spec_cfg.get("verifier")
                if isinstance(ver_cfg, Mapping):
                    raw_taps = ver_cfg.get("target_layer_ids")
                    if raw_taps is None:
                        raw_aux = ver_cfg.get("aux_hidden_state_layer_ids")
                        if raw_aux is not None:
                            raw_taps = raw_aux
                            taps_one_based = True
        if raw_taps is not None:
            if taps_one_based:
                max_idx = (int(num_target_layers) - 1) if num_target_layers is not None else None
                taps = tuple(
                    min(max_idx, max(0, int(x) - 1)) if max_idx is not None else max(0, int(x) - 1)
                    for x in raw_taps
                )
            else:
                taps = tuple(int(x) for x in raw_taps)
        else:
            n_tgt = num_target_layers if num_target_layers is not None else 36
            taps = default_eagle3_target_layer_ids(int(n_tgt))

        raw_rs = base.get("rope_scaling")
        rope_scaling = dict(raw_rs) if isinstance(raw_rs, Mapping) else None

        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            max_position_embeddings=max_pos,
            target_vocab_size=eff_t_vocab,
            draft_vocab_size=draft_vocab_size,
            target_hidden_size=eff_t_hidden,
            norm_before_residual=norm_before_residual,
            target_layer_ids=taps,
            attention_bias=bool(base.get("attention_bias", False)),
            qk_norm=bool(base.get("qk_norm", False)),
            has_fc_norm=bool(base.get("norm_before_fc", False)),
            rope_scaling=rope_scaling,
        )


class Eagle3Attention(nn.Module):
    def __init__(self, config: Eagle3HFConfig) -> None:
        super().__init__()
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.scaling = 1.0 / math.sqrt(float(self.head_dim))
        in_dim = 2 * int(config.hidden_size)
        self.q_proj = nn.Linear(in_dim, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(in_dim, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(in_dim, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm: _RMSNorm | None = (
            _RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.k_norm: _RMSNorm | None = (
            _RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )

    def forward(
        self,
        cat_in: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        seq_len = int(cat_in.shape[1])
        end_pos = start_pos + seq_len

        q = self.q_proj(cat_in).view(1, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(cat_in).view(1, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(cat_in).view(1, seq_len, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = _apply_rotary(q.transpose(1, 2), cos, sin)
        k = _apply_rotary(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        k_cache[:, :, start_pos:end_pos, :].copy_(
            k if k.dtype == k_cache.dtype else k.to(dtype=k_cache.dtype)
        )
        v_cache[:, :, start_pos:end_pos, :].copy_(
            v if v.dtype == v_cache.dtype else v.to(dtype=v_cache.dtype)
        )

        k_all = k_cache[:, :, :end_pos, :]
        v_all = v_cache[:, :, :end_pos, :]
        if k_all.dtype != q.dtype:
            k_all = k_all.to(dtype=q.dtype)
        if v_all.dtype != q.dtype:
            v_all = v_all.to(dtype=q.dtype)

        if seq_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=None,
                is_causal=False,
                scale=self.scaling,
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )
        elif start_pos == 0:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=None,
                is_causal=True,
                scale=self.scaling,
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )
        else:
            q_pos = torch.arange(start_pos, end_pos, device=q.device).unsqueeze(1)
            k_pos = torch.arange(end_pos, device=q.device).unsqueeze(0)
            causal_mask = (k_pos <= q_pos).view(1, 1, seq_len, end_pos)
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=causal_mask,
                is_causal=False,
                scale=self.scaling,
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )

        attn_out = attn_out.transpose(1, 2).reshape(1, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Eagle3DecoderLayer(nn.Module):
    def __init__(self, config: Eagle3HFConfig) -> None:
        super().__init__()
        self.norm_before_residual = bool(config.norm_before_residual)
        self.input_layernorm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Eagle3Attention(config)
        self.mlp = _SwiGLUMLP(config.hidden_size, config.intermediate_size, bias=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        if self.norm_before_residual:
            h_norm = self.hidden_norm(hidden_states)
            residual = h_norm
        else:
            residual = hidden_states
            h_norm = self.hidden_norm(hidden_states)

        emb_norm = self.input_layernorm(inputs_embeds)
        cat_in = torch.cat((emb_norm, h_norm), dim=-1)
        attn_out = self.self_attn(
            cat_in,
            cos=cos,
            sin=sin,
            k_cache=k_cache,
            v_cache=v_cache,
            start_pos=start_pos,
        )
        hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class HFEagle3Drafter(nn.Module):
    """HuggingFace EAGLE-3 single-layer autoregressive drafter with reduced draft vocabulary.

    Supports both speculators format (transformer_layer_config + norm_before_residual)
    and flat SGLang/EAGLE-3 checkpoints, mapping draft token IDs to target IDs via
    target_token_id = draft_token_id + d2t[draft_token_id].
    """

    d2t: torch.Tensor
    t2d: torch.Tensor

    def __init__(
        self,
        config: Eagle3HFConfig,
        *,
        shared_embed_tokens: nn.Module | torch.Tensor | None = None,
        own_embed_tokens: bool = True,
        max_seq_len: int = 4096,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.max_seq_len = int(max_seq_len)
        self._kv_capacity = self.max_seq_len + 32

        object.__setattr__(self, "_shared_embed_tokens", shared_embed_tokens)
        object.__setattr__(self, "_draft_int4_lm_head", None)
        self.quantized_int4: bool = False
        if own_embed_tokens or shared_embed_tokens is None:
            self.embed_tokens: nn.Embedding | None = nn.Embedding(
                config.target_vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = None

        t_hidden = config.target_hidden_size if config.target_hidden_size is not None else config.hidden_size
        self._fc_in_dim = len(config.target_layer_ids) * int(t_hidden)
        self.fc_norm: nn.Module | None = (
            _RMSNorm(self._fc_in_dim, eps=config.rms_norm_eps) if config.has_fc_norm else None
        )
        self.fc: nn.Module = nn.Linear(self._fc_in_dim, config.hidden_size, bias=False)
        self.layers = nn.ModuleList([Eagle3DecoderLayer(config)])
        self.norm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.draft_vocab_size, bias=False)

        self.register_buffer("d2t", torch.zeros(config.draft_vocab_size, dtype=torch.long))
        t2d_init = torch.zeros(config.target_vocab_size, dtype=torch.bool)
        t2d_init[: min(config.draft_vocab_size, config.target_vocab_size)] = True
        self.register_buffer("t2d", t2d_init)

        eff_dev = (
            torch.device(device)
            if device is not None
            else (_module_device(shared_embed_tokens) if shared_embed_tokens is not None else torch.device("cpu"))
        )
        eff_dtype = (
            dtype
            if dtype is not None
            else (_module_dtype(shared_embed_tokens, torch.float32) if shared_embed_tokens is not None else torch.float32)
        )
        self._device = eff_dev
        self._dtype = eff_dtype

        self.to(device=eff_dev, dtype=eff_dtype)
        self.d2t = self.d2t.to(device=eff_dev, dtype=torch.long)
        self.t2d = self.t2d.to(device=eff_dev, dtype=torch.bool)
        self._init_static_buffers(eff_dev, eff_dtype)

        self._committed_len: int = 0
        self._pending_chunks: list[tuple[torch.Tensor, list[int], bool | None]] = []
        self._last_draft_hidden: torch.Tensor | None = None
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0

    def _init_static_buffers(self, device: torch.device, dtype: torch.dtype) -> None:
        cos_t, sin_t = _build_rope_tables(
            head_dim=self.config.head_dim,
            max_seq_len=self._kv_capacity,
            rope_theta=self.config.rope_theta,
            device=device,
            rope_scaling=self.config.rope_scaling,
        )
        self.register_buffer("_cos_cache", cos_t.to(dtype=dtype), persistent=False)
        self.register_buffer("_sin_cache", sin_t.to(dtype=dtype), persistent=False)
        self._k_cache = torch.empty(
            (1, self.config.num_key_value_heads, self._kv_capacity, self.config.head_dim),
            device=device,
            dtype=dtype,
        )
        self._v_cache = torch.empty(
            (1, self.config.num_key_value_heads, self._kv_capacity, self.config.head_dim),
            device=device,
            dtype=dtype,
        )

    def _ensure_kv_device_dtype(self) -> None:
        w = self.norm.weight
        if w.device != self._device or w.dtype != self._dtype:
            self._device = w.device
            self._dtype = w.dtype
            self._init_static_buffers(w.device, w.dtype)
            q4_head = object.__getattribute__(self, "_draft_int4_lm_head")
            if isinstance(q4_head, (Int4MtpLinear, ScreenedInt4DraftHead)) and q4_head.qweight.device != w.device:
                moved = q4_head.to(device=w.device)
                if isinstance(moved, ScreenedInt4DraftHead):
                    moved._ensure_scratch(w.device, w.dtype)
                object.__setattr__(self, "_draft_int4_lm_head", moved)

    @torch.no_grad()
    def _build_draft_int4_lm_head(
        self, group_size: int = 128
    ) -> Int4MtpLinear | ScreenedInt4DraftHead | None:
        w, b = _dense_lm_head_weight_bias_from(self.lm_head)
        if w is None:
            return None
        w_dev = w if w.device == self._device else w.to(device=self._device)
        b_dev = None if b is None else (b if b.device == self._device else b.to(device=self._device))
        svd_rank = _resolve_draft_head_svd_rank(int(w_dev.shape[0]), int(w_dev.shape[1]))
        head: Int4MtpLinear | ScreenedInt4DraftHead = (
            ScreenedInt4DraftHead.from_weight(
                w_dev,
                b_dev,
                group_size=group_size,
                svd_rank=svd_rank,
                screen_k=_resolve_draft_head_screen_k(int(w_dev.shape[0])),
            )
            if svd_rank > 0
            else Int4MtpLinear.from_weight(w_dev, b_dev, group_size=group_size)
        )
        object.__setattr__(self, "_draft_int4_lm_head", head)
        return head

    @torch.no_grad()
    def quantize_int4_(
        self,
        group_size: int = 128,
        quantize_lm_head: bool = True,
    ) -> HFEagle3Drafter:
        """Quantize EAGLE-3 backbone (with fused gate_up_q4) and attach _draft_int4_lm_head."""
        self._ensure_kv_device_dtype()
        if isinstance(self.fc, nn.Linear):
            self.fc = Int4MtpLinear.from_weight(self.fc.weight, self.fc.bias, group_size=group_size)
        for layer in self.layers:
            assert isinstance(layer, Eagle3DecoderLayer)
            attn = layer.self_attn
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sub = getattr(attn, pname)
                if isinstance(sub, nn.Linear):
                    setattr(
                        attn,
                        pname,
                        Int4MtpLinear.from_weight(sub.weight, sub.bias, group_size=group_size),
                    )
            layer.mlp.quantize_int4_(group_size=group_size)
        if quantize_lm_head:
            self._build_draft_int4_lm_head(group_size=group_size)
        self.quantized_int4 = True
        return self

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(self.config.target_layer_ids)

    @property
    def committed_len(self) -> int:
        return self._committed_len

    @property
    def pending_len(self) -> int:
        return sum(int(feat.shape[1]) for feat, _, _ in self._pending_chunks)

    @property
    def seq_len(self) -> int:
        return self._committed_len + self.pending_len

    def draft_to_target_ids(self, device: torch.device | None = None) -> torch.Tensor:
        dev = device if device is not None else self.d2t.device
        d2t_t = self.d2t if (self.d2t.device == dev and self.d2t.dtype == torch.long) else self.d2t.to(device=dev, dtype=torch.long)
        return torch.arange(int(d2t_t.shape[0]), device=dev, dtype=torch.long) + d2t_t

    def _embed_tensor(self, ids_t: torch.Tensor) -> torch.Tensor:
        if self.embed_tokens is not None:
            out = self.embed_tokens(ids_t)
            if out.device != self._device or out.dtype != self._dtype:
                out = out.to(device=self._device, dtype=self._dtype)
            return out
        shared = object.__getattribute__(self, "_shared_embed_tokens")
        if shared is None:
            raise RuntimeError("HFEagle3Drafter has neither own embed_tokens nor shared_embed_tokens")
        return _call_shared_embed(shared, ids_t, device=self._device, dtype=self._dtype)

    def _embed(self, token_ids: Sequence[int]) -> torch.Tensor:
        ids_t = torch.tensor([[int(t) for t in token_ids]], dtype=torch.long, device=self._device)
        return self._embed_tensor(ids_t)

    def reset(self) -> None:
        self._committed_len = 0
        self._pending_chunks.clear()
        self._last_draft_hidden = None
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        if target <= self._committed_len:
            self._committed_len = target
            self._pending_chunks.clear()
            if target == 0:
                self._last_draft_hidden = None
            return
        keep_pending = target - self._committed_len
        if keep_pending >= self.pending_len:
            return
        trimmed: list[tuple[torch.Tensor, list[int], bool | None]] = []
        rem = keep_pending
        for feat, toks, shifted in self._pending_chunks:
            if rem <= 0:
                break
            cl = int(feat.shape[1])
            if cl <= rem:
                trimmed.append((feat, toks, shifted))
                rem -= cl
            else:
                trimmed.append((feat[:, :rem, :], toks[:rem], shifted))
                rem = 0
        self._pending_chunks = trimmed

    def observe_tokens(
        self,
        tokens: Sequence[int],
        target_features: Any = None,
        *,
        shifted: bool | None = None,
    ) -> None:
        self._ensure_kv_device_dtype()
        if target_features is None:
            return
        cat = _concat_target_features(
            target_features,
            self.config.target_layer_ids,
            expected_dim=self._fc_in_dim,
            device=self._device,
            dtype=self._dtype,
        )
        if cat is None or int(cat.shape[1]) <= 0:
            return
        tok_list = [int(t) for t in tokens]
        feat_len = int(cat.shape[1])
        if shifted is True:
            aligned = tok_list[-feat_len:]
            self._pending_chunks.append((cat, aligned, True))
        elif shifted is False:
            self._pending_chunks.append((cat, tok_list[-feat_len:], False))
        else:
            # Prefill passes prompt + first_tok (len > feat_len), already aligned to the tail.
            if len(tok_list) > feat_len:
                self._pending_chunks.append((cat, tok_list[-feat_len:], True))
            else:
                self._pending_chunks.append((cat, tok_list, None))

    def on_accept(self, n_accepted: int, *, new_seq_len: int | None = None) -> None:
        n_acc = max(0, int(n_accepted))
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)
        if new_seq_len is not None:
            self.crop(new_seq_len)

    def _resolve_pending_inputs(
        self, last_token: int
    ) -> tuple[torch.Tensor, list[int]] | None:
        if not self._pending_chunks:
            return None
        feats: list[torch.Tensor] = []
        toks_out: list[int] = []
        n_chunks = len(self._pending_chunks)
        for ci, (feat, raw_toks, shifted) in enumerate(self._pending_chunks):
            fl = int(feat.shape[1])
            is_last_chunk = ci == n_chunks - 1
            if shifted is True:
                aligned = list(raw_toks[-fl:])
            elif shifted is False:
                if is_last_chunk:
                    aligned = list(raw_toks[1:fl]) + [int(last_token)]
                else:
                    next_toks = self._pending_chunks[ci + 1][1]
                    nxt = int(next_toks[0]) if next_toks else int(last_token)
                    aligned = list(raw_toks[1:fl]) + [nxt]
            else:
                if fl == 1:
                    aligned = [int(last_token)] if is_last_chunk else [int(raw_toks[0])]
                elif self._committed_len == 0 and ci == 0 and len(raw_toks) == fl:
                    # Unshifted prompt tokens paired with prompt features: shift by +1 and append last_token.
                    aligned = list(raw_toks[1:fl]) + [int(last_token)]
                elif is_last_chunk and len(raw_toks) == fl and raw_toks[-1] != int(last_token):
                    aligned = list(raw_toks[1:fl]) + [int(last_token)]
                else:
                    aligned = list(raw_toks[-fl:])
            while len(aligned) < fl:
                aligned.append(int(last_token))
            feats.append(feat)
            toks_out.extend(aligned[:fl])

        self._pending_chunks.clear()
        cat_feat = feats[0] if len(feats) == 1 else torch.cat(feats, dim=1)
        return cat_feat, toks_out

    def _run_layer(
        self,
        emb: torch.Tensor,
        hidden: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        seq_len = int(emb.shape[1])
        end_pos = start_pos + seq_len
        cos = self._cos_cache[start_pos:end_pos].view(1, 1, seq_len, self.config.head_dim)
        sin = self._sin_cache[start_pos:end_pos].view(1, 1, seq_len, self.config.head_dim)
        if cos.dtype != emb.dtype:
            cos = cos.to(emb.dtype)
            sin = sin.to(emb.dtype)
        layer = self.layers[0]
        return layer(
            emb,
            hidden,
            cos=cos,
            sin=sin,
            k_cache=self._k_cache,
            v_cache=self._v_cache,
            start_pos=start_pos,
        )

    @torch.no_grad()
    def propose(
        self,
        last_token: int,
        max_k: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        self._ensure_kv_device_dtype()
        if int(max_k) <= 0:
            self._last_proposed_k = 0
            return [], [], []

        resolved = self._resolve_pending_inputs(int(last_token))
        if resolved is not None:
            raw_feat, aligned_toks = resolved
            ctx_len = int(raw_feat.shape[1])
            if self._committed_len + ctx_len > self.max_seq_len:
                room = max(0, self.max_seq_len - self._committed_len)
                if room == 0:
                    self._last_proposed_k = 0
                    return [], [], []
                raw_feat = raw_feat[:, :room, :]
                aligned_toks = aligned_toks[:room]
                ctx_len = room

            feat_in = self.fc_norm(raw_feat) if self.fc_norm is not None else raw_feat
            h_proj = self.fc(feat_in)
            emb_in = self._embed(aligned_toks)
            h_out = self._run_layer(emb_in, h_proj, start_pos=self._committed_len)
            self._committed_len += ctx_len
            cur_hidden = h_out[:, -1:, :]
            self._last_draft_hidden = cur_hidden
        else:
            if self._last_draft_hidden is None:
                self._last_proposed_k = 0
                return [], [], []
            cur_hidden = self._last_draft_hidden

        saved_committed = self._committed_len
        k_eff = min(int(max_k), max(0, self._kv_capacity - saved_committed))
        if k_eff <= 0:
            self._last_proposed_k = 0
            return [], [], []

        spec_pos = saved_committed
        q4_head: Int4MtpLinear | None = object.__getattribute__(self, "_draft_int4_lm_head")

        if temperature <= 0.0 and q4_head is not None:
            out_buf = torch.empty((k_eff,), dtype=torch.long, device=self._device)
            for step in range(k_eff):
                q4_head.forward_argmax(
                    self.norm(cur_hidden).reshape(1, -1),
                    d2t=self.d2t,
                    out_tok=out_buf[step : step + 1],
                )
                if step + 1 < k_eff:
                    emb_next = self._embed_tensor(out_buf[step : step + 1].view(1, 1))
                    cur_hidden = self._run_layer(emb_next, cur_hidden, start_pos=spec_pos)
                    spec_pos += 1
            draft_tokens = [int(t) for t in out_buf.tolist()]
            draft_dists = [
                _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
                for t in draft_tokens
            ]
            confidences = [1.0] * len(draft_tokens)
        elif temperature <= 0.0:
            draft_to_target = self.draft_to_target_ids(device=self._device)
            target_id_ts: list[torch.Tensor] = []
            for step in range(k_eff):
                draft_logits = self.lm_head(self.norm(cur_hidden))[0, 0, :]
                draft_id_t = torch.argmax(draft_logits)
                target_id_t = draft_to_target[draft_id_t]
                target_id_ts.append(target_id_t)
                if step + 1 < k_eff:
                    emb_next = self._embed_tensor(target_id_t.view(1, 1))
                    cur_hidden = self._run_layer(emb_next, cur_hidden, start_pos=spec_pos)
                    spec_pos += 1
            draft_tokens = [int(t) for t in torch.stack(target_id_ts).cpu().tolist()]
            draft_dists = [
                _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
                for t in draft_tokens
            ]
            confidences = [1.0] * len(draft_tokens)
        else:
            draft_to_target = self.draft_to_target_ids(device=self._device)
            draft_tokens = []
            draft_dists = []
            confidences = []
            for step in range(k_eff):
                draft_logits = self.lm_head(self.norm(cur_hidden))[0, 0, :]
                vec = draft_logits.detach().to(dtype=torch.float32)
                sub_probs = _logits_to_probs(vec, temperature=temperature, top_p=top_p)
                draft_id = _sample_from_probs(sub_probs, rng=rng)
                target_id = int(draft_to_target[draft_id].item())
                p_tok = float(sub_probs[draft_id].item())
                dist = _DraftDistribution(
                    token_id=target_id,
                    prob_of_token=p_tok,
                    sub_probs=sub_probs,
                    top_token_ids=draft_to_target,
                    is_point_mass=False,
                )
                draft_tokens.append(target_id)
                draft_dists.append(dist)
                confidences.append(p_tok)
                if step + 1 < k_eff:
                    emb_next = self._embed([target_id])
                    cur_hidden = self._run_layer(emb_next, cur_hidden, start_pos=spec_pos)
                    spec_pos += 1

        self.crop(saved_committed)
        self._last_proposed_k = len(draft_tokens)
        return draft_tokens, draft_dists, confidences

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path,
        target_runner: Any = None,
        *,
        draft_bits: int | None = None,
        max_seq_len: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> HFEagle3Drafter:
        raw_cfg = _read_config_json(repo_or_path)
        raw_sd = _load_weights_dict(repo_or_path)

        cleaned: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            nk = k
            for prefix in ("draft_model.", "model."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix) :]
                    break
            if nk.startswith("midlayer."):
                nk = "layers.0." + nk[len("midlayer.") :]
            elif nk == "draft_id_to_target_id":
                nk = "d2t"
            cleaned[nk] = v

        cfg = Eagle3HFConfig.from_dict(
            raw_cfg,
            num_target_layers=_infer_target_num_layers(target_runner),
            target_hidden_size=_infer_target_hidden_size(target_runner),
            target_vocab_size=_infer_target_vocab_size(target_runner),
        )
        cfg.qk_norm = any(k.endswith((".q_norm.weight", ".k_norm.weight")) for k in cleaned)
        cfg.attention_bias = any(k.endswith(".q_proj.bias") for k in cleaned)
        cfg.has_fc_norm = "fc_norm.weight" in cleaned

        if "lm_head.weight" in cleaned and cleaned["lm_head.weight"].ndim == 2:
            cfg.draft_vocab_size = int(cleaned["lm_head.weight"].shape[0])
        if "embed_tokens.weight" in cleaned and cleaned["embed_tokens.weight"].ndim == 2:
            cfg.target_vocab_size = int(cleaned["embed_tokens.weight"].shape[0])
        elif "t2d" in cleaned and cleaned["t2d"].ndim == 1:
            cfg.target_vocab_size = int(cleaned["t2d"].shape[0])
        if "fc.weight" in cleaned and cleaned["fc.weight"].ndim == 2:
            in_dim = int(cleaned["fc.weight"].shape[1])
            t_h = cfg.target_hidden_size or cfg.hidden_size
            if in_dim != len(cfg.target_layer_ids) * t_h and t_h > 0 and in_dim % t_h == 0:
                n_taps = in_dim // t_h
                if n_taps == 3:
                    n_tgt = _infer_target_num_layers(target_runner) or 36
                    cfg.target_layer_ids = default_eagle3_target_layer_ids(n_tgt)
                else:
                    n_tgt = _infer_target_num_layers(target_runner) or 36
                    cfg.target_layer_ids = tuple(build_target_layer_ids(n_tgt, n_taps))

        shared_embed, shared_lm_head = _resolve_target_embed_and_head(target_runner)
        has_own_embed = "embed_tokens.weight" in cleaned
        eff_dev, eff_dtype = _infer_runner_device_dtype(target_runner, device, dtype)
        eff_max_seq = (
            int(max_seq_len)
            if max_seq_len is not None
            else int(getattr(target_runner, "max_seq_len", 4096))
        )

        drafter = cls(
            cfg,
            shared_embed_tokens=shared_embed,
            own_embed_tokens=has_own_embed,
            max_seq_len=eff_max_seq,
            device=eff_dev,
            dtype=eff_dtype,
        )

        load_sd: dict[str, torch.Tensor] = {}
        for k, v in cleaned.items():
            if k == "d2t":
                load_sd[k] = v.to(device=eff_dev, dtype=torch.long)
            elif k == "t2d":
                load_sd[k] = v.to(device=eff_dev, dtype=torch.bool)
            elif k == "embed_tokens.weight" and not has_own_embed:
                continue
            else:
                load_sd[k] = v.to(device=eff_dev, dtype=eff_dtype)
        drafter.load_state_dict(load_sd, strict=False)
        if draft_bits is None:
            total_bytes = _parameter_bytes(drafter) + _lm_head_bytes(shared_lm_head)
            if (
                eff_dev.type == "cuda"
                and _drafter_int4_enabled()
                and total_bytes >= 256 * 1024 * 1024
            ):
                drafter.quantize_int4_(group_size=128, quantize_lm_head=True)
        else:
            _maybe_quantize_drafter(drafter, draft_bits)
            if (
                eff_dev.type == "cuda"
                and _drafter_int4_enabled()
                and int(draft_bits) in (2, 3, 4)
                and _lm_head_bytes(drafter.lm_head) >= 64 * 1024 * 1024
            ):
                drafter._build_draft_int4_lm_head(group_size=128)
        return drafter.eval()


class SmallModelDrafter:
    """Universal sibling draft model wrapper backed by a MATE FastDecodeRunner."""

    def __init__(
        self,
        draft_runner: FastDecodeRunner,
        *,
        valid_vocab_size: int | None = None,
    ) -> None:
        self.draft_runner = draft_runner
        self._draft_vocab_size = _infer_target_vocab_size(draft_runner)
        self.valid_vocab_size = (
            valid_vocab_size if valid_vocab_size is not None else self._draft_vocab_size
        )
        self._committed_tokens: list[int] = []
        self._kv_tokens: list[int] = []
        self._kv_synced_len: int = 0
        self._last_synced_logits: torch.Tensor | None = None
        self._last_synced_logits_len: int = -1
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return ()

    @property
    def seq_len(self) -> int:
        return self._kv_synced_len

    def reset(self) -> None:
        self.draft_runner.reset()
        self._committed_tokens.clear()
        self._kv_tokens.clear()
        self._kv_synced_len = 0
        self._last_synced_logits = None
        self._last_synced_logits_len = -1
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        if target < len(self._kv_tokens):
            self.draft_runner.crop(target)
            del self._kv_tokens[target:]
            self._kv_synced_len = len(self._kv_tokens)
            self._last_synced_logits = None
            self._last_synced_logits_len = -1
        if target < len(self._committed_tokens):
            del self._committed_tokens[target:]

    def observe_tokens(
        self,
        tokens: Sequence[int],
        target_features: Any = None,
    ) -> None:
        del target_features
        if tokens:
            self._committed_tokens.extend(int(t) for t in tokens)

    def on_accept(self, n_accepted: int, *, new_seq_len: int | None = None) -> None:
        n_acc = max(0, int(n_accepted))
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)
        if new_seq_len is not None:
            self.crop(new_seq_len)

    def _can_use_greedy_m1(self, temperature: float) -> bool:
        if temperature > 0.0:
            return False
        if not callable(getattr(self.draft_runner, "decode_step_m1_greedy", None)):
            return False
        return not (
            self.valid_vocab_size is not None
            and self._draft_vocab_size is not None
            and int(self.valid_vocab_size) < int(self._draft_vocab_size)
        )

    def _prepare_desired_prefix(self, last_token: int) -> list[int] | None:
        tok_i = int(last_token)
        if not self._committed_tokens or self._committed_tokens[-1] != tok_i:
            self._committed_tokens.append(tok_i)
        desired = self._committed_tokens
        if len(desired) > self.draft_runner.max_seq_len:
            if len(self._kv_tokens) >= self.draft_runner.max_seq_len:
                return None
            desired = desired[: self.draft_runner.max_seq_len]

        # Retain all matching accepted draft KV slots; only crop diverged tail if present.
        limit = min(len(self._kv_tokens), len(desired))
        lcp = 0
        while lcp < limit and self._kv_tokens[lcp] == desired[lcp]:
            lcp += 1
        if lcp < len(self._kv_tokens):
            self.draft_runner.crop(lcp)
            del self._kv_tokens[lcp:]
            self._kv_synced_len = lcp
            self._last_synced_logits = None
            self._last_synced_logits_len = -1
        return desired

    def _sync_committed_prefix(self, desired: list[int]) -> torch.Tensor | None:
        unsynced = desired[len(self._kv_tokens) :]
        if not unsynced:
            if self._last_synced_logits is not None and self._last_synced_logits_len == len(desired):
                return self._last_synced_logits
            rewind_to = max(0, len(desired) - 1)
            self.draft_runner.crop(rewind_to)
            del self._kv_tokens[rewind_to:]
            self._kv_synced_len = len(self._kv_tokens)
            self._last_synced_logits = None
            self._last_synced_logits_len = -1
            unsynced = desired[len(self._kv_tokens) :]

        if len(self._kv_tokens) == 0:
            logits_1v = self.draft_runner.prefill(unsynced)
        elif len(unsynced) == 1:
            logits_1v, _ = self.draft_runner.decode_step_m1(unsynced[0], len(self._kv_tokens))
        elif len(unsynced) <= 16 and callable(getattr(self.draft_runner, "verify_tokens", None)):
            out = self.draft_runner.verify_tokens(unsynced, start_pos=len(self._kv_tokens))
            logits_1v = out[:, -1, :]
        else:
            out = self.draft_runner.forward_tokens(unsynced, start_pos=len(self._kv_tokens))
            logits_1v = out[:, -1, :]

        self._kv_tokens.extend(unsynced)
        self._kv_synced_len = len(self._kv_tokens)
        self._last_synced_logits = logits_1v.detach().clone()
        self._last_synced_logits_len = self._kv_synced_len
        return self._last_synced_logits

    def _propose_greedy_m1(
        self,
        desired: list[int],
        max_k: int,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        unsynced = desired[len(self._kv_tokens) :]
        if not unsynced:
            rewind_to = max(0, len(desired) - 1)
            self.draft_runner.crop(rewind_to)
            del self._kv_tokens[rewind_to:]
            self._kv_synced_len = len(self._kv_tokens)
            unsynced = desired[len(self._kv_tokens) :]

        if len(self._kv_tokens) == 0:
            logits_1v = self.draft_runner.prefill(unsynced)
            first_tok_t = torch.argmax(logits_1v[0]).reshape(1)
            self._kv_tokens = list(unsynced)
        elif len(unsynced) <= 4:
            pos = len(self._kv_tokens)
            for t in unsynced[:-1]:
                self.draft_runner.decode_step_m1_greedy(t, pos)
                pos += 1
            first_tok_t = self.draft_runner.decode_step_m1_greedy(unsynced[-1], pos)
            self._kv_tokens.extend(unsynced)
        elif len(unsynced) <= 16 and callable(getattr(self.draft_runner, "verify_tokens", None)):
            out = self.draft_runner.verify_tokens(unsynced, start_pos=len(self._kv_tokens))
            first_tok_t = torch.argmax(out[0, -1, :]).reshape(1)
            self._kv_tokens.extend(unsynced)
        else:
            out = self.draft_runner.forward_tokens(unsynced, start_pos=len(self._kv_tokens))
            first_tok_t = torch.argmax(out[0, -1, :]).reshape(1)
            self._kv_tokens.extend(unsynced)

        committed_kv_len = len(self._kv_tokens)
        self._kv_synced_len = committed_kv_len
        self._last_synced_logits = None
        self._last_synced_logits_len = -1

        room = max(0, self.draft_runner.max_seq_len - committed_kv_len)
        k_eff = min(int(max_k), room + 1)
        if k_eff <= 0:
            self._last_proposed_k = 0
            return [], [], []

        tok_ts: list[torch.Tensor] = [first_tok_t.reshape(1).clone()]
        cur_tok_t = tok_ts[0]
        spec_pos = committed_kv_len
        for _ in range(k_eff - 1):
            nxt_t = self.draft_runner.decode_step_m1_greedy(cur_tok_t, spec_pos)
            spec_pos += 1
            nxt_saved = nxt_t.reshape(1).clone()
            tok_ts.append(nxt_saved)
            cur_tok_t = nxt_saved

        draft_tokens = [int(t) for t in torch.cat(tok_ts, dim=0).cpu().tolist()]
        if len(draft_tokens) > 1:
            self._kv_tokens.extend(draft_tokens[:-1])
        self._kv_synced_len = len(self._kv_tokens)

        draft_dists = [
            _DraftDistribution(token_id=t, prob_of_token=1.0, is_point_mass=True)
            for t in draft_tokens
        ]
        confidences = [1.0] * len(draft_tokens)
        self._last_proposed_k = len(draft_tokens)
        return draft_tokens, draft_dists, confidences

    @torch.no_grad()
    def propose(
        self,
        last_token: int,
        max_k: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        if int(max_k) <= 0:
            self._last_proposed_k = 0
            return [], [], []

        desired = self._prepare_desired_prefix(int(last_token))
        if desired is None:
            self._last_proposed_k = 0
            return [], [], []

        if self._can_use_greedy_m1(temperature):
            return self._propose_greedy_m1(desired, int(max_k))

        logits_1v = self._sync_committed_prefix(desired)
        if logits_1v is None:
            self._last_proposed_k = 0
            return [], [], []

        committed_kv_len = self._kv_synced_len
        room = max(0, self.draft_runner.max_seq_len - committed_kv_len)
        k_eff = min(int(max_k), room + 1)
        if k_eff <= 0:
            self._last_proposed_k = 0
            return [], [], []

        draft_tokens: list[int] = []
        draft_dists: list[_DraftDistribution] = []
        confidences: list[float] = []

        cur_logits = logits_1v[0]
        spec_pos = committed_kv_len
        for step in range(k_eff):
            tok, dist, conf = _sample_token_and_dist(
                cur_logits,
                temperature=temperature,
                top_p=top_p,
                valid_vocab_size=self.valid_vocab_size,
                rng=rng,
            )
            draft_tokens.append(tok)
            draft_dists.append(dist)
            confidences.append(conf)

            if step + 1 < k_eff:
                next_logits_1v, _ = self.draft_runner.decode_step_m1(tok, spec_pos)
                self._kv_tokens.append(tok)
                cur_logits = next_logits_1v[0]
                spec_pos += 1

        self._kv_synced_len = len(self._kv_tokens)
        if k_eff > 1:
            self._last_synced_logits = None
            self._last_synced_logits_len = -1
        self._last_proposed_k = len(draft_tokens)
        return draft_tokens, draft_dists, confidences

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path,
        target_runner: Any = None,
        *,
        draft_bits: int | None = 4,
        max_seq_len: int | None = None,
        kv_mode: str = "r4kv",
        use_cuda_graph: bool = True,
        use_screened_head: bool | str = "auto",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        trust_remote_code: bool = False,
    ) -> SmallModelDrafter:
        from transformers import AutoModelForCausalLM

        eff_dev, eff_dtype = _infer_runner_device_dtype(target_runner, device, dtype)
        eff_max_seq = (
            int(max_seq_len)
            if max_seq_len is not None
            else int(getattr(target_runner, "max_seq_len", 4096))
        )
        load_kw: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(repo_or_path), dtype=eff_dtype, **load_kw
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                str(repo_or_path), torch_dtype=eff_dtype, **load_kw
            )
        model = model.to(device=eff_dev, dtype=eff_dtype).eval()
        _maybe_quantize_drafter(model, draft_bits, quantize_lm_head=True)

        eff_screened: bool | str = use_screened_head if eff_dev.type == "cuda" else False
        draft_runner = FastDecodeRunner(
            model,
            max_seq_len=eff_max_seq,
            kv_mode=kv_mode,
            use_cuda_graph=use_cuda_graph,
            use_screened_head=eff_screened,
        )
        t_vocab = _infer_target_vocab_size(target_runner)
        d_vocab = _infer_target_vocab_size(draft_runner)
        eff_valid_vocab = min(t_vocab, d_vocab) if (t_vocab is not None and d_vocab is not None) else d_vocab
        return cls(draft_runner, valid_vocab_size=eff_valid_vocab)


def _peek_safetensors_keys(weights_path: Path) -> set[str]:
    try:
        from safetensors import safe_open

        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            return set(f.keys())
    except (OSError, RuntimeError, ValueError, ImportError):
        return set()


def _is_inkling_mtp_config(cfg: Mapping[str, Any]) -> bool:
    model_type = str(cfg.get("model_type", "")).strip().lower()
    text_cfg = cfg.get("text_config")
    text_mtype = (
        str(text_cfg.get("model_type", "")).strip().lower()
        if isinstance(text_cfg, Mapping)
        else ""
    )
    archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
    if "inkling" in model_type or "inkling" in text_mtype or any("inkling" in a for a in archs):
        return True
    mtp_cfg = cfg.get("mtp_config")
    return bool(
        isinstance(mtp_cfg, Mapping)
        and any(k in mtp_cfg for k in ("local_layer_ids", "target_layer_ids", "sliding_window_size"))
    )


def detect_draft_model_kind(repo_or_path: str | Path) -> str:
    """Inspect local or HuggingFace checkpoint and return drafter kind.

    Returns one of: 'native_mtp', 'inkling_mtp', 'dflash', 'eagle3', or 'small_lm'.
    """
    p = Path(repo_or_path)
    if p.is_file() and p.name in ("mtp_drafter.safetensors", "mtp.safetensors"):
        cfg: dict[str, Any] = {}
        cand_cfg = p.parent / "config.json"
        if cand_cfg.is_file():
            try:
                cfg = json.loads(cand_cfg.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg = {}
        if _is_inkling_mtp_config(cfg):
            return "inkling_mtp"
        keys = _peek_safetensors_keys(p)
        if "mask_embed" in keys:
            return "inkling_mtp"
        return "native_mtp"

    if p.is_dir():
        cand_drafter = p / "mtp_drafter.safetensors"
        cand_mtp = p / "mtp.safetensors"
        has_drafter = cand_drafter.is_file()
        has_mtp = cand_mtp.is_file()
        if has_drafter or has_mtp:
            cfg = {}
            cand_cfg = p / "config.json"
            if cand_cfg.is_file():
                try:
                    cfg = json.loads(cand_cfg.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    cfg = {}
            if _is_inkling_mtp_config(cfg):
                return "inkling_mtp"
            mtp_file = cand_drafter if has_drafter else cand_mtp
            keys = _peek_safetensors_keys(mtp_file)
            if "mask_embed" in keys:
                return "inkling_mtp"
            if has_drafter or any(
                k.startswith(("mtp.", "model.mtp.", "nextn.", "model.nextn.")) for k in keys
            ):
                return "native_mtp"
            return "inkling_mtp"

    cfg = _read_config_json(repo_or_path)

    spec_type = str(cfg.get("speculators_model_type", "")).strip().lower()
    model_type = str(cfg.get("model_type", "")).strip().lower()
    archs = [str(a).lower() for a in (cfg.get("architectures") or [])]

    if (
        isinstance(cfg.get("dflash_config"), Mapping)
        or spec_type in ("dflash", "dflash2")
        or "dflash" in model_type
        or any("dflash" in a for a in archs)
        or (
            cfg.get("block_size") is not None
            and (cfg.get("mask_token_id") is not None or cfg.get("target_layer_ids") is not None)
        )
    ):
        return "dflash"

    if (
        spec_type in ("eagle3", "eagle-3")
        or "eagle3" in model_type
        or "eagle_3" in model_type
        or any("eagle3" in a or "eagle" in a for a in archs)
        or isinstance(cfg.get("eagle_config"), Mapping)
        or "draft_vocab_size" in cfg
        or ("transformer_layer_config" in cfg and "norm_before_residual" in cfg)
    ):
        return "eagle3"

    return "small_lm"


def load_chat_drafter(
    draft_model: str | Path | HFDFlashDrafter | HFEagle3Drafter | SmallModelDrafter | NativeMTPDrafter | Any,
    target_runner: Any,
    *,
    draft_bits: int | None = None,
    max_seq_len: int | None = None,
    **kwargs: Any,
) -> HFDFlashDrafter | HFEagle3Drafter | SmallModelDrafter | NativeMTPDrafter | Any:
    """Auto-detect and load a Native MTP, Inkling MTP, DFlash, EAGLE-3, or sibling small-LM drafter."""
    from .inkling_mtp import InklingMtpDrafter

    if isinstance(
        draft_model,
        (HFDFlashDrafter, HFEagle3Drafter, SmallModelDrafter, NativeMTPDrafter, InklingMtpDrafter),
    ):
        return draft_model

    kind = detect_draft_model_kind(draft_model)
    if kind == "native_mtp":
        eff_dev, eff_dtype = _infer_runner_device_dtype(
            target_runner, kwargs.pop("device", None), kwargs.pop("dtype", None)
        )
        embed, lm_head = _resolve_target_embed_and_head(target_runner)
        eff_max_seq = (
            int(max_seq_len)
            if max_seq_len is not None
            else int(getattr(target_runner, "max_seq_len", 2048))
        )
        t_cfg = getattr(getattr(target_runner, "model", None), "config", None)
        quantize_4bit = bool(kwargs.pop("quantize_4bit", draft_bits == 4))
        return NativeMTPDrafter.from_safetensors(
            draft_model,
            config=kwargs.pop("config", t_cfg),
            device=eff_dev,
            dtype=eff_dtype,
            embed_tokens=kwargs.pop("embed_tokens", embed),
            lm_head=kwargs.pop("lm_head", lm_head),
            quantize_4bit=quantize_4bit,
            max_seq_len=eff_max_seq,
            **kwargs,
        )
    if kind == "inkling_mtp":
        eff_dev, eff_dtype = _infer_runner_device_dtype(
            target_runner, kwargs.pop("device", None), kwargs.pop("dtype", None)
        )
        embed, lm_head = _resolve_target_embed_and_head(target_runner)
        quantize_4bit = bool(kwargs.pop("quantize_4bit", draft_bits == 4))
        return InklingMtpDrafter.from_safetensors(
            draft_model,
            embed_weight=kwargs.pop("embed_weight", embed),
            lm_head=kwargs.pop("lm_head", lm_head),
            device=eff_dev,
            dtype=eff_dtype,
            quantize_4bit=quantize_4bit,
            **kwargs,
        )
    if kind == "dflash":
        return HFDFlashDrafter.from_pretrained(
            draft_model,
            target_runner,
            draft_bits=draft_bits,
            max_seq_len=max_seq_len,
            **kwargs,
        )
    if kind == "eagle3":
        return HFEagle3Drafter.from_pretrained(
            draft_model,
            target_runner,
            draft_bits=draft_bits,
            max_seq_len=max_seq_len,
            **kwargs,
        )
    eff_bits = 4 if draft_bits is None else draft_bits
    return SmallModelDrafter.from_pretrained(
        draft_model,
        target_runner,
        draft_bits=eff_bits,
        max_seq_len=max_seq_len,
        **kwargs,
    )


def wrap_drafter_in_router(
    drafter: HFDFlashDrafter | HFEagle3Drafter | SmallModelDrafter | NativeMTPDrafter | Any,
    target_runner: Any = None,
    *,
    config: UnifiedSpeculatorRouterConfig | None = None,
    max_verify_len: int | None = None,
    **router_kwargs: Any,
) -> UnifiedSpeculatorRouter:
    """Wire a chat drafter into UnifiedSpeculatorRouter and configure target layer taps."""
    from .inkling_mtp import InklingMtpDrafter

    taps = getattr(drafter, "target_layer_ids", None)
    if target_runner is not None and taps:
        set_taps = getattr(target_runner, "set_tap_layers", None)
        if callable(set_taps):
            set_taps(taps)

    if config is None:
        is_dflash2_tree = (
            isinstance(drafter, HFDFlashDrafter)
            and drafter.candidate_selector is not None
            and os.environ.get("MATE_DFLASH2_TREE", "1").strip() != "0"
        )
        if max_verify_len is not None:
            eff_max_m = max(2, int(max_verify_len))
        elif is_dflash2_tree:
            env_nodes = os.environ.get("MATE_DFLASH2_TREE_NODES", "").strip()
            if env_nodes.isdigit():
                eff_max_m = max(2, min(16, int(env_nodes)))
            else:
                eff_max_m = max(8, int(drafter.block_size))
        elif isinstance(drafter, HFDFlashDrafter):
            eff_max_m = max(2, int(drafter.block_size))
        elif isinstance(drafter, InklingMtpDrafter):
            eff_max_m = max(2, int(drafter.config.block_size))
        else:
            eff_max_m = 8
        valid_vocab = _infer_target_vocab_size(target_runner)
        config = UnifiedSpeculatorRouterConfig(
            max_verify_len=eff_max_m,
            enable_tier1_suffix=False,
            use_token_recycling=False,
            use_tree_verify=is_dflash2_tree,
            enable_dloop=False,
            valid_vocab_size=valid_vocab,
        )

    if isinstance(drafter, (HFDFlashDrafter, InklingMtpDrafter)):
        return UnifiedSpeculatorRouter(config=config, block_drafter=drafter, **router_kwargs)
    return UnifiedSpeculatorRouter(config=config, ar_drafter=drafter, **router_kwargs)


def load_draft_model_router(
    draft_model: Any,
    target_runner: Any,
    *,
    draft_bits: int | None = None,
    **kwargs: Any,
) -> UnifiedSpeculatorRouter:
    """Load an optional HF draft model or pass through an existing router."""
    if isinstance(draft_model, UnifiedSpeculatorRouter):
        return draft_model
    drafter = load_chat_drafter(draft_model, target_runner, draft_bits=draft_bits, **kwargs)
    return wrap_drafter_in_router(drafter, target_runner)


_load_draft_model_router = load_draft_model_router

from . import fast_decode as _fd

if hasattr(_fd, "register_draft_model_loader"):
    _fd.register_draft_model_loader(load_draft_model_router)


__all__ = [
    "DFlashHFConfig",
    "Eagle3Attention",
    "Eagle3DecoderLayer",
    "Eagle3HFConfig",
    "HFDFlashDrafter",
    "HFEagle3Drafter",
    "Qwen3DFlashAttention",
    "Qwen3DFlashDecoderLayer",
    "ScreenedInt4DraftHead",
    "SmallModelDrafter",
    "build_target_layer_ids",
    "default_eagle3_target_layer_ids",
    "detect_draft_model_kind",
    "load_chat_drafter",
    "load_draft_model_router",
    "wrap_drafter_in_router",
]
