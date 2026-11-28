"""Whole-model CPU fast decode runner backed by IH4-VNNI R8 GEMV and R4KV Mojo kernels."""
from __future__ import annotations

from collections.abc import Sequence
import ctypes
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ._bridge import (
    alloc_aligned_u8,
    build_ih4_u7_luts,
    cpu_arena_create,
    cpu_arena_destroy,
    cpu_forward_layers_hrq_m,
    cpu_fwht_quant_i16_xsum,
    cpu_pool_create,
    cpu_pool_destroy,
    cpu_prefer_u7_lut,
    cpu_suffix_propose,
    cpu_suffix_speculate,
    get_lib,
    hrq_forward_layers_available,
    hrq_repack,
    ih4_cpu_gemv_r8,
    ih4_cpu_gemv_u7,
    np_ptr,
    repack_cptc_r8,
    repack_cptc_u7_rows,
)
from ._hf_utils import _extract_rmsnorm_params, _precompute_rope_tables, _unwrap_text_backbone
from ._sampling import _is_eos, _sample_next_token
from .cptc import IH4_DP4A_INV_SCALE, is_ih4_dp4a_lut
from .fused_proj import FusedTrellisProjection
from .linear import HRQLinear, TrellisLinear
from .quantize import hrq_format_bits, hrq_format_name


def _next_pow2_min64(dim: int) -> int:
    p = 64
    while p < dim:
        p <<= 1
    return p


def _as_f32_np(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.float32).numpy(), dtype=np.float32)


def _as_i8_np(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.int8).numpy(), dtype=np.int8)


def _extract_ih4_meta(lin: TrellisLinear, label: str) -> tuple[int, int, int, int, float, int]:
    lut = lin.lut_f32.detach().cpu().numpy()
    if not is_ih4_dp4a_lut(lut):
        raise ValueError(f"{label} does not use an IH4 codebook (lut_f32[0]={float(lut[0]):.6g})")
    if lin.bits not in (2, 3, 4):
        raise ValueError(f"{label} has unsupported CPU R8 bitwidth bits={lin.bits} (expected 2, 3, or 4)")
    if lin.subspace_dim not in (64, 128):
        raise ValueError(f"{label} has unsupported subspace_dim={lin.subspace_dim} (expected 64 or 128)")
    if lin.padded_in != lin.in_features:
        raise ValueError(
            f"{label} has padded_in={lin.padded_in} != in_features={lin.in_features}; "
            "CPU fast runner requires in_features divisible by subspace_dim"
        )
    inv_scale = float(lut[0]) if float(lut[0]) > 0.0 else float(IH4_DP4A_INV_SCALE)
    return int(lin.bits), int(lin.trellis_depth), int(lin.a0), int(lin.a1), inv_scale, int(lin.subspace_dim)


def _repack_single_trellis(
    lin: TrellisLinear,
    label: str,
    use_u7: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int, float, int]:
    bits, depth, a0, a1, inv_scale, sub = _extract_ih4_meta(lin, label)
    tile_rows = 256 // sub
    n_blocks = (lin.out_features + tile_rows - 1) // tile_rows
    n_groups = lin.in_features // sub
    packed_np = np.ascontiguousarray(lin.packed.detach().cpu().numpy(), dtype=np.uint8)
    ts_np = _as_f32_np(lin.tile_scales)
    signs_np = _as_i8_np(lin.signs_in)
    bias_np = _as_f32_np(lin.bias) if lin.bias is not None else None
    if use_u7 and depth == 10:
        repacked = repack_cptc_u7_rows(packed_np, n_blocks, n_groups, bits, depth)
    else:
        repacked = repack_cptc_r8(packed_np, n_blocks, n_groups, bits, depth)
    return repacked, ts_np, signs_np, bias_np, bits, depth, a0, a1, inv_scale, sub


def _repack_fused_siblings(
    siblings: Sequence[nn.Module],
    label: str,
    use_u7: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int, int, int, int, float, int]:
    if len(siblings) == 1 and isinstance(siblings[0], FusedTrellisProjection):
        fused = siblings[0]
        if not fused.has_contiguous_packed or fused.fused_linear is None:
            raise ValueError(f"{label} FusedTrellisProjection must have shared_signs and contiguous splits")
        return _repack_single_trellis(fused.fused_linear, label, use_u7=use_u7)

    linears: list[TrellisLinear] = []
    for idx, mod in enumerate(siblings):
        if not isinstance(mod, TrellisLinear):
            raise TypeError(f"{label}[{idx}] must be TrellisLinear, got {type(mod).__name__}")
        linears.append(mod)

    ref = linears[0]
    bits, depth, a0, a1, inv_scale, sub = _extract_ih4_meta(ref, f"{label}[0]")
    tile_rows = 256 // sub
    for idx, m in enumerate(linears[1:], start=1):
        mb, md, ma0, ma1, _, msub = _extract_ih4_meta(m, f"{label}[{idx}]")
        if (mb, md, ma0, ma1, msub) != (bits, depth, a0, a1, sub):
            raise ValueError(
                f"{label} sibling {idx} geometry/codebook mismatch: "
                f"({mb},{md},{ma0},{ma1},{msub}) != ({bits},{depth},{a0},{a1},{sub})"
            )
        if m.in_features != ref.in_features or not bool(torch.equal(m.signs_in, ref.signs_in)):
            raise ValueError(f"{label} sibling {idx} does not share input dim and signs_in")
    for idx, m in enumerate(linears[:-1]):
        if m.out_features % tile_rows != 0:
            raise ValueError(
                f"{label} sibling {idx} out_features={m.out_features} not divisible by tile_rows={tile_rows}"
            )

    packed_cat = torch.cat([m.packed.detach().cpu() for m in linears], dim=0).contiguous().numpy()
    ts_cat = _as_f32_np(torch.cat([m.tile_scales.detach().cpu() for m in linears], dim=0))
    signs_np = _as_i8_np(ref.signs_in)

    total_out = sum(int(m.out_features) for m in linears)
    n_blocks = (total_out + tile_rows - 1) // tile_rows
    n_groups = ref.in_features // sub
    if use_u7 and depth == 10:
        repacked = repack_cptc_u7_rows(packed_cat, n_blocks, n_groups, bits, depth)
    else:
        repacked = repack_cptc_r8(packed_cat, n_blocks, n_groups, bits, depth)

    has_bias = any(m.bias is not None for m in linears)
    bias_np: np.ndarray | None = None
    if has_bias:
        bias_np = np.zeros((total_out,), dtype=np.float32)
        off = 0
        for m in linears:
            n = int(m.out_features)
            if m.bias is not None:
                bias_np[off : off + n] = _as_f32_np(m.bias)
            off += n

    return repacked, ts_cat, signs_np, bias_np, bits, depth, a0, a1, inv_scale, sub


def _infer_rope_theta(config: Any) -> float:
    if config is None:
        return 10000.0
    theta = getattr(config, "rope_theta", None)
    if isinstance(theta, (int, float)) and theta > 0:
        return float(theta)
    rope_params = getattr(config, "rope_parameters", None)
    if isinstance(rope_params, dict):
        t = rope_params.get("rope_theta")
        if isinstance(t, (int, float)) and t > 0:
            return float(t)
    return 10000.0


def _synthesize_rope_tables(
    max_seq_len: int,
    head_dim: int,
    rope_theta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build compact RoPE [max_seq_len, head_dim // 2] FP32 cos/sin tables for HRQ."""
    half = head_dim // 2
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(head_dim)))
    pos = np.arange(max_seq_len, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    return (
        np.ascontiguousarray(np.cos(freqs), dtype=np.float32),
        np.ascontiguousarray(np.sin(freqs), dtype=np.float32),
    )


def _repack_hrq_single(
    lin: nn.Module,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    if not isinstance(lin, HRQLinear):
        raise TypeError(f"{label} must be HRQLinear, got {type(lin).__name__}")
    if lin.padded_in != lin.in_features:
        raise ValueError(
            f"{label} has padded_in={lin.padded_in} != in_features={lin.in_features}; "
            "CPU HRQ runner requires in_features divisible by 128"
        )
    codes_np = np.ascontiguousarray(lin.codes.detach().cpu().numpy(), dtype=np.uint8)
    scales_np = np.ascontiguousarray(lin.scales_f16.detach().cpu().numpy(), dtype=np.float16)
    signs_np = _as_i8_np(lin.signs_in)
    bias_np = _as_f32_np(lin.bias) if lin.bias is not None else None
    packed, repacked_scales = hrq_repack(
        lin.hrq_fmt, codes_np, scales_np, lin.out_features, lin.in_features
    )
    return packed, repacked_scales, signs_np, bias_np, int(lin.hrq_fmt)


def _repack_hrq_fused_siblings(
    siblings: Sequence[nn.Module],
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    linears: list[HRQLinear] = []
    for idx, mod in enumerate(siblings):
        if not isinstance(mod, HRQLinear):
            raise TypeError(f"{label}[{idx}] must be HRQLinear, got {type(mod).__name__}")
        if mod.padded_in != mod.in_features:
            raise ValueError(
                f"{label}[{idx}] has padded_in={mod.padded_in} != in_features={mod.in_features}; "
                "CPU HRQ runner requires in_features divisible by 128"
            )
        linears.append(mod)

    ref = linears[0]
    fmt = int(ref.hrq_fmt)
    for idx, m in enumerate(linears[1:], start=1):
        if int(m.hrq_fmt) != fmt:
            raise ValueError(f"{label} sibling {idx} hrq_fmt={m.hrq_fmt} != {fmt}")
        if m.in_features != ref.in_features or not bool(torch.equal(m.signs_in, ref.signs_in)):
            raise ValueError(f"{label} sibling {idx} does not share input dim and signs_in")

    codes_cat = np.ascontiguousarray(
        torch.cat([m.codes.detach().cpu() for m in linears], dim=0).contiguous().numpy(),
        dtype=np.uint8,
    )
    scales_cat = np.ascontiguousarray(
        torch.cat([m.scales_f16.detach().cpu() for m in linears], dim=0).contiguous().numpy(),
        dtype=np.float16,
    )
    signs_np = _as_i8_np(ref.signs_in)
    total_out = sum(int(m.out_features) for m in linears)
    packed, repacked_scales = hrq_repack(fmt, codes_cat, scales_cat, total_out, ref.in_features)

    has_bias = any(m.bias is not None for m in linears)
    bias_np: np.ndarray | None = None
    if has_bias:
        bias_np = np.zeros((total_out,), dtype=np.float32)
        off = 0
        for m in linears:
            n = int(m.out_features)
            if m.bias is not None:
                bias_np[off : off + n] = _as_f32_np(m.bias)
            off += n

    return packed, repacked_scales, signs_np, bias_np, fmt


class CpuFastDecodeRunner:
    """Zero-Python-overhead CPU decode runner for HRQ and IH4 Llama/Qwen2/Qwen3 models.

    Auto-detects HRQLinear vs CPTC-IH4 TrellisLinear layers, repacks weights once into
    64-byte-aligned AVX2 buffers, pre-allocates 4-bit R4KV caches, and executes all
    Transformer layers (plus fused final RMSNorm + lm_head for HRQ) in a single C-ABI call.
    """

    def __init__(
        self,
        model: nn.Module,
        max_seq_len: int = 2048,
        m_max: int = 8,
        num_threads: int = 0,
        use_u7_lut: bool | None = None,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        if not (1 <= m_max <= 8):
            raise ValueError(f"m_max must be in [1, 8], got {m_max}")

        self.pool_ptr: int = 0
        self.arena_ptr: int = 0
        self._closed: bool = False
        self._buffers: list[np.ndarray] = []

        backbone, lm_head, config = _unwrap_text_backbone(model)
        layers = getattr(backbone, "layers", None)
        if layers is None or len(layers) < 1:
            raise ValueError("model.model.layers must be a non-empty ModuleList")

        self.num_layers = int(len(layers))
        self.max_seq_len = int(max_seq_len)
        self.m_max = int(m_max)
        self.seq_len = 0
        self._lib = get_lib()
        _configure_frontier_lib(self._lib)

        embed_mod = getattr(backbone, "embed_tokens", None)
        if embed_mod is None:
            raise ValueError("backbone must expose embed_tokens")
        if isinstance(embed_mod, nn.Embedding):
            self._embed_weight: np.ndarray | None = _as_f32_np(embed_mod.weight)
            self._embed_fallback: nn.Module | None = None
            self.hidden_dim = int(self._embed_weight.shape[1])
            self._buffers.append(self._embed_weight)
        else:
            self._embed_weight = None
            self._embed_fallback = embed_mod
            self.hidden_dim = int(getattr(config, "hidden_size", 0))

        final_norm = getattr(backbone, "norm", None)
        final_norm_params = _extract_rmsnorm_params(final_norm)
        if final_norm_params is None:
            raise ValueError("backbone.norm must be a standard RMSNorm module")
        fn_w, fn_eps, fn_woff = final_norm_params
        self._final_norm_w = _as_f32_np(fn_w)
        self.rms_eps = float(fn_eps)
        self.weight_offset = float(fn_woff)
        self._buffers.append(self._final_norm_w)
        if self.hidden_dim <= 0:
            self.hidden_dim = int(self._final_norm_w.shape[0])

        # Inspect layer 0 geometry and auto-detect HRQ vs CPTC-IH4 backend.
        attn0 = layers[0].self_attn
        mlp0 = layers[0].mlp
        q0 = attn0.q_proj
        k0 = attn0.k_proj
        o0 = attn0.o_proj
        g0 = mlp0.gate_proj
        self.num_threads: int = int(num_threads)
        self.kv_bits: int = 4
        self._is_hrq: bool = isinstance(q0, HRQLinear)
        self.codec: str = "hrq" if self._is_hrq else "ih4"
        self.hrq_fmt: int = 0
        self._hrq_qkv_fmt: int = 0
        self._hrq_o_fmt: int = 0
        self._hrq_gu_fmt: int = 0
        self._hrq_down_fmt: int = 0
        self._has_qk_norm: bool = False
        self._lm_head_hrq_fmt: int = 0

        if self._is_hrq:
            if not hrq_forward_layers_available():
                raise RuntimeError(
                    "libmate.so does not export HRQ CPU forward kernels "
                    "(mate_hrq_repack / mate_cpu_forward_layers_hrq_m)"
                )
            if self.weight_offset != 0.0:
                raise ValueError(
                    f"CPU HRQ runner requires standard RMSNorm weight_offset=0.0, got {self.weight_offset}"
                )
            self.use_u7_lut: bool = False
        else:
            q0_lin = q0.fused_linear if isinstance(q0, FusedTrellisProjection) else q0
            q0_depth = int(getattr(q0_lin, "trellis_depth", 0))
            want_u7 = cpu_prefer_u7_lut() if use_u7_lut is None else bool(use_u7_lut)
            self.use_u7_lut = bool(
                want_u7 and q0_depth == 10 and hasattr(self._lib, "mate_cpu_forward_layers_u7_m")
            )
        self._u7_luts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        head_dim = getattr(attn0, "head_dim", None)
        if not isinstance(head_dim, int) or head_dim <= 0:
            cfg_hd = getattr(config, "head_dim", None)
            if isinstance(cfg_hd, int) and cfg_hd > 0:
                head_dim = cfg_hd
            else:
                n_h_cfg = int(getattr(config, "num_attention_heads", 0))
                head_dim = self.hidden_dim // n_h_cfg
        self.head_dim = int(head_dim)
        self.padded_head_dim = _next_pow2_min64(self.head_dim)
        self.q_dim = int(q0.out_features)
        self.kv_dim = int(k0.out_features)
        self.qkv_dim = self.q_dim + 2 * self.kv_dim
        self.n_heads = self.q_dim // self.head_dim
        self.n_kv_heads = self.kv_dim // self.head_dim
        self.inter_dim = int(g0.out_features)
        self.rope_theta = _infer_rope_theta(config)
        self.rope_interleaved = False

        # Precompute RoPE tables from backbone.rotary_emb when available (or synthesize for HRQ).
        rotary_emb = getattr(backbone, "rotary_emb", None)
        if rotary_emb is not None:
            cos_t, sin_t = _precompute_rope_tables(
                rotary_emb,
                max_seq_len=self.max_seq_len,
                head_dim=self.head_dim,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
            self.rope_dim = int(cos_t.shape[-1])
            if self._is_hrq:
                half = self.head_dim // 2
                self._cos_cache = _as_f32_np(cos_t[:, :half])
                self._sin_cache = _as_f32_np(sin_t[:, :half])
            else:
                self._cos_cache = _as_f32_np(cos_t)
                self._sin_cache = _as_f32_np(sin_t)
            self._buffers.extend([self._cos_cache, self._sin_cache])
        elif self._is_hrq:
            self._cos_cache, self._sin_cache = _synthesize_rope_tables(
                self.max_seq_len, self.head_dim, self.rope_theta
            )
            self.rope_dim = self.head_dim
            self._buffers.extend([self._cos_cache, self._sin_cache])
        else:
            self._cos_cache = None
            self._sin_cache = None
            self.rope_dim = self.head_dim

        # Per-layer pointer arrays.
        n_l = self.num_layers
        self._in_norm_w_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._post_norm_w_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._q_norm_w_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._k_norm_w_ptrs = np.zeros((n_l,), dtype=np.int64)

        self._qkv_r8_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._qkv_ts_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._qkv_signs_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._qkv_bias_ptrs = np.zeros((n_l,), dtype=np.int64)

        self._o_r8_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._o_ts_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._o_signs_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._o_bias_ptrs = np.zeros((n_l,), dtype=np.int64)

        self._gu_r8_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._gu_ts_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._gu_signs_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._gu_bias_ptrs = np.zeros((n_l,), dtype=np.int64)

        self._down_r8_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._down_ts_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._down_signs_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._down_bias_ptrs = np.zeros((n_l,), dtype=np.int64)

        self._kv_k_packed_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._kv_k_scales_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._kv_v_packed_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._kv_v_scales_ptrs = np.zeros((n_l,), dtype=np.int64)
        self._layer_bits = np.zeros((n_l, 4), dtype=np.int32)

        self._kv_k_packed: list[np.ndarray] = []
        self._kv_k_scales: list[np.ndarray] = []
        self._kv_v_packed: list[np.ndarray] = []
        self._kv_v_scales: list[np.ndarray] = []

        ref_depth: int | None = None
        ref_a0: int | None = None
        ref_a1: int | None = None
        ref_inv_scale: float | None = None
        ref_sub: int | None = None
        ref_o_sub: int | None = None
        ref_down_sub: int | None = None

        kv_bpt = self.padded_head_dim // 2
        kv_groups = self.padded_head_dim // 32

        for l_idx, layer in enumerate(layers):
            in_np = _extract_rmsnorm_params(layer.input_layernorm)
            post_np = _extract_rmsnorm_params(layer.post_attention_layernorm)
            if in_np is None or post_np is None:
                raise ValueError(f"layer {l_idx} norms must be standard RMSNorm modules")
            in_w = _as_f32_np(in_np[0])
            post_w = _as_f32_np(post_np[0])
            self._buffers.extend([in_w, post_w])
            self._in_norm_w_ptrs[l_idx] = np_ptr(in_w)
            self._post_norm_w_ptrs[l_idx] = np_ptr(post_w)

            attn = layer.self_attn
            mlp = layer.mlp

            qn = getattr(attn, "q_norm", None)
            kn = getattr(attn, "k_norm", None)
            if qn is not None:
                qn_p = _extract_rmsnorm_params(qn)
                if qn_p is None:
                    raise ValueError(f"layer {l_idx} q_norm must be standard RMSNorm")
                qn_w = _as_f32_np(qn_p[0])
                self._buffers.append(qn_w)
                self._q_norm_w_ptrs[l_idx] = np_ptr(qn_w)
            if kn is not None:
                kn_p = _extract_rmsnorm_params(kn)
                if kn_p is None:
                    raise ValueError(f"layer {l_idx} k_norm must be standard RMSNorm")
                kn_w = _as_f32_np(kn_p[0])
                self._buffers.append(kn_w)
                self._k_norm_w_ptrs[l_idx] = np_ptr(kn_w)

            def _bind(res, r8_arr, ts_arr, sg_arr, b_arr):
                r8, ts, sg, bias = res[0], res[1], res[2], res[3]
                self._buffers.extend([r8, ts, sg])
                r8_arr[l_idx] = np_ptr(r8)
                ts_arr[l_idx] = np_ptr(ts)
                sg_arr[l_idx] = np_ptr(sg)
                if bias is not None:
                    self._buffers.append(bias)
                    b_arr[l_idx] = np_ptr(bias)

            if self._is_hrq:
                qkv_res = _repack_hrq_fused_siblings(
                    [attn.q_proj, attn.k_proj, attn.v_proj], f"layer{l_idx}.qkv"
                )
                o_res = _repack_hrq_single(attn.o_proj, f"layer{l_idx}.o_proj")
                gu_res = _repack_hrq_fused_siblings(
                    [mlp.gate_proj, mlp.up_proj], f"layer{l_idx}.gate_up"
                )
                down_res = _repack_hrq_single(mlp.down_proj, f"layer{l_idx}.down_proj")

                if any(r[3] is not None for r in (qkv_res, o_res, gu_res, down_res)):
                    raise ValueError(f"layer {l_idx} HRQ linear bias is not supported in fused HRQ runner")

                if l_idx == 0:
                    self._hrq_qkv_fmt = qkv_res[4]
                    self._hrq_o_fmt = o_res[4]
                    self._hrq_gu_fmt = gu_res[4]
                    self._hrq_down_fmt = down_res[4]
                else:
                    if (
                        qkv_res[4] != self._hrq_qkv_fmt
                        or o_res[4] != self._hrq_o_fmt
                        or gu_res[4] != self._hrq_gu_fmt
                        or down_res[4] != self._hrq_down_fmt
                    ):
                        raise ValueError(
                            f"layer {l_idx} HRQ formats ({qkv_res[4]},{o_res[4]},{gu_res[4]},{down_res[4]}) "
                            f"differ from layer 0 ({self._hrq_qkv_fmt},{self._hrq_o_fmt},"
                            f"{self._hrq_gu_fmt},{self._hrq_down_fmt})"
                        )

                _bind(qkv_res, self._qkv_r8_ptrs, self._qkv_ts_ptrs, self._qkv_signs_ptrs, self._qkv_bias_ptrs)
                _bind(o_res, self._o_r8_ptrs, self._o_ts_ptrs, self._o_signs_ptrs, self._o_bias_ptrs)
                _bind(gu_res, self._gu_r8_ptrs, self._gu_ts_ptrs, self._gu_signs_ptrs, self._gu_bias_ptrs)
                _bind(down_res, self._down_r8_ptrs, self._down_ts_ptrs, self._down_signs_ptrs, self._down_bias_ptrs)
            else:
                qkv_res = _repack_fused_siblings(
                    [attn.q_proj, attn.k_proj, attn.v_proj], f"layer{l_idx}.qkv", use_u7=self.use_u7_lut
                )
                o_res = _repack_single_trellis(attn.o_proj, f"layer{l_idx}.o_proj", use_u7=self.use_u7_lut)
                gu_res = _repack_fused_siblings(
                    [mlp.gate_proj, mlp.up_proj], f"layer{l_idx}.gate_up", use_u7=self.use_u7_lut
                )
                down_res = _repack_single_trellis(mlp.down_proj, f"layer{l_idx}.down_proj", use_u7=self.use_u7_lut)

                for res, name in (
                    (qkv_res, "qkv"),
                    (o_res, "o"),
                    (gu_res, "gu"),
                    (down_res, "down"),
                ):
                    _, _, _, _, _, depth, a0, a1, inv_sc, _ = res
                    if ref_depth is None:
                        ref_depth, ref_a0, ref_a1, ref_inv_scale = depth, a0, a1, inv_sc
                    elif (depth, a0, a1) != (ref_depth, ref_a0, ref_a1):
                        raise ValueError(
                            f"layer {l_idx}.{name} trellis params ({depth},{a0},{a1}) "
                            f"differ from model ({ref_depth},{ref_a0},{ref_a1})"
                        )

                if ref_sub is None:
                    ref_sub = qkv_res[9]
                    ref_o_sub = o_res[9]
                    ref_down_sub = down_res[9]
                else:
                    if qkv_res[9] != ref_sub or gu_res[9] != ref_sub:
                        raise ValueError(f"layer {l_idx} qkv/gu subspace_dim mismatch")
                    if o_res[9] != ref_o_sub or down_res[9] != ref_down_sub:
                        raise ValueError(f"layer {l_idx} o/down subspace_dim mismatch")

                self._layer_bits[l_idx, 0] = qkv_res[4]
                self._layer_bits[l_idx, 1] = o_res[4]
                self._layer_bits[l_idx, 2] = gu_res[4]
                self._layer_bits[l_idx, 3] = down_res[4]

                _bind(qkv_res, self._qkv_r8_ptrs, self._qkv_ts_ptrs, self._qkv_signs_ptrs, self._qkv_bias_ptrs)
                _bind(o_res, self._o_r8_ptrs, self._o_ts_ptrs, self._o_signs_ptrs, self._o_bias_ptrs)
                _bind(gu_res, self._gu_r8_ptrs, self._gu_ts_ptrs, self._gu_signs_ptrs, self._gu_bias_ptrs)
                _bind(down_res, self._down_r8_ptrs, self._down_ts_ptrs, self._down_signs_ptrs, self._down_bias_ptrs)

            # Allocate 64-byte-aligned 4-bit R4KV buffers per layer.
            kp = alloc_aligned_u8(self.n_kv_heads * self.max_seq_len * kv_bpt, alignment=64).reshape(
                self.n_kv_heads, self.max_seq_len, kv_bpt
            )
            vp = alloc_aligned_u8(self.n_kv_heads * self.max_seq_len * kv_bpt, alignment=64).reshape(
                self.n_kv_heads, self.max_seq_len, kv_bpt
            )
            ks = np.zeros((self.n_kv_heads, self.max_seq_len, kv_groups), dtype=np.float16)
            vs = np.zeros((self.n_kv_heads, self.max_seq_len, kv_groups), dtype=np.float16)
            kp.fill(0)
            vp.fill(0)
            self._kv_k_packed.append(kp)
            self._kv_k_scales.append(ks)
            self._kv_v_packed.append(vp)
            self._kv_v_scales.append(vs)
            self._kv_k_packed_ptrs[l_idx] = np_ptr(kp)
            self._kv_k_scales_ptrs[l_idx] = np_ptr(ks)
            self._kv_v_packed_ptrs[l_idx] = np_ptr(vp)
            self._kv_v_scales_ptrs[l_idx] = np_ptr(vs)

        if self._is_hrq:
            self._has_qk_norm = bool(np.all(self._q_norm_w_ptrs != 0) and np.all(self._k_norm_w_ptrs != 0))
            self.hrq_fmt = self._hrq_qkv_fmt
            self.bits: int | float = hrq_format_bits(self._hrq_qkv_fmt)
            self.codec = hrq_format_name(self._hrq_qkv_fmt)
            self.trellis_depth = 0
            self.a0 = 0
            self.a1 = 0
            self.inv_scale = 0.0
            self.subspace_dim = 128
            self.o_subspace_dim = 128
            self.down_subspace_dim = 128
        else:
            assert ref_depth is not None and ref_a0 is not None and ref_a1 is not None
            assert ref_inv_scale is not None and ref_sub is not None
            assert ref_o_sub is not None and ref_down_sub is not None

            self.bits = int(self._layer_bits[0, 0])
            self.trellis_depth = ref_depth
            self.a0 = ref_a0
            self.a1 = ref_a1
            self.inv_scale = ref_inv_scale
            self.subspace_dim = ref_sub
            self.o_subspace_dim = ref_o_sub
            self.down_subspace_dim = ref_down_sub

            if self.use_u7_lut:
                self._u7_luts = build_ih4_u7_luts(self.a0, self.a1)

        # Configure lm_head (HRQ fused path, IH4 TrellisLinear u7/R8 fast path, dense FP32, or fallback).
        self._lm_head_kind: str = "fallback"
        self._lm_head_mod: nn.Module | None = None
        self._lm_head_r8: np.ndarray | None = None
        self._lm_head_ts: np.ndarray | None = None
        self._lm_head_signs: np.ndarray | None = None
        self._lm_head_bias: np.ndarray | None = None
        self._lm_head_w: np.ndarray | None = None
        self._lm_head_w_t: np.ndarray | None = None
        self._lm_head_meta: tuple[int, int, int, int, float, int] | None = None
        self._lm_head_u7_luts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        if (
            self._is_hrq
            and isinstance(lm_head, HRQLinear)
            and lm_head.padded_in == lm_head.in_features
            and lm_head.bias is None
        ):
            lm_res = _repack_hrq_single(lm_head, "lm_head")
            self._lm_head_kind = "hrq"
            self._lm_head_r8, self._lm_head_ts, self._lm_head_signs, self._lm_head_bias = (
                lm_res[0], lm_res[1], lm_res[2], lm_res[3],
            )
            self._lm_head_hrq_fmt = lm_res[4]
            self.vocab_size = int(lm_head.out_features)
            self._buffers.extend([self._lm_head_r8, self._lm_head_ts, self._lm_head_signs])
        elif isinstance(lm_head, TrellisLinear) and is_ih4_dp4a_lut(
            lm_head.lut_f32.detach().cpu().numpy()
        ) and lm_head.bits in (2, 3, 4) and lm_head.padded_in == lm_head.in_features:
            lm_use_u7 = bool(self.use_u7_lut and int(lm_head.trellis_depth) == 10)
            lm_res = _repack_single_trellis(lm_head, "lm_head", use_u7=lm_use_u7)
            self._lm_head_kind = "ih4_u7" if lm_use_u7 else "ih4_r8"
            self._lm_head_r8, self._lm_head_ts, self._lm_head_signs, self._lm_head_bias = (
                lm_res[0], lm_res[1], lm_res[2], lm_res[3],
            )
            self._lm_head_meta = lm_res[4:]
            if lm_use_u7:
                self._lm_head_u7_luts = build_ih4_u7_luts(lm_res[6], lm_res[7])
            self.vocab_size = int(lm_head.out_features)
            self._buffers.extend([self._lm_head_r8, self._lm_head_ts, self._lm_head_signs])
            if self._lm_head_bias is not None:
                self._buffers.append(self._lm_head_bias)
        elif isinstance(lm_head, nn.Linear):
            self._lm_head_kind = "dense_f32"
            w_f32 = _as_f32_np(lm_head.weight)
            self._lm_head_w = w_f32
            self._lm_head_bias = _as_f32_np(lm_head.bias) if lm_head.bias is not None else None
            self.vocab_size = int(lm_head.out_features)
            self._buffers.append(self._lm_head_w)
            if not hasattr(self._lib, "mate_cpu_norm_head_argmax_f32"):
                self._lm_head_w_t = np.ascontiguousarray(w_f32.T)
                self._buffers.append(self._lm_head_w_t)
            if self._lm_head_bias is not None:
                self._buffers.append(self._lm_head_bias)
        else:
            self._lm_head_kind = "fallback"
            self._lm_head_mod = lm_head
            self.vocab_size = int(getattr(lm_head, "out_features", getattr(config, "vocab_size", 0)))

        # Create persistent thread pool and static decode arena for the IH4 backend.
        if not self._is_hrq:
            self.pool_ptr = cpu_pool_create(num_threads)
            self.arena_ptr = cpu_arena_create(
                self.m_max,
                self.hidden_dim,
                self.qkv_dim,
                self.inter_dim,
                max(self.vocab_size, 64),
                min(self.subspace_dim, self.o_subspace_dim, self.down_subspace_dim),
            )

    def reset(self) -> None:
        """Reset KV sequence length to 0."""
        self.seq_len = 0

    def crop(self, seq_len: int) -> None:
        """Trim KV sequence length to seq_len (or by abs(seq_len) if negative)."""
        if seq_len < 0:
            self.seq_len = max(0, self.seq_len - abs(int(seq_len)))
        else:
            self.seq_len = max(0, min(self.seq_len, int(seq_len)))

    def memory_stats(self) -> dict[str, Any]:
        """Return live memory footprint and state summary for this CPU runner."""
        kv_bytes = int(
            sum(a.nbytes for a in self._kv_k_packed)
            + sum(a.nbytes for a in self._kv_k_scales)
            + sum(a.nbytes for a in self._kv_v_packed)
            + sum(a.nbytes for a in self._kv_v_scales)
        )
        weight_bytes = int(sum(a.nbytes for a in self._buffers))
        return {
            "backend": "cpu_hrq" if self._is_hrq else "cpu_ih4",
            "codec": self.codec,
            "seq_len": self.seq_len,
            "max_seq_len": self.max_seq_len,
            "num_layers": self.num_layers,
            "kv_bits": self.kv_bits,
            "kv_bytes": kv_bytes,
            "weight_bytes": weight_bytes,
            "total_bytes": weight_bytes + kv_bytes,
            "num_threads": self.num_threads,
        }

    def close(self) -> None:
        """Destroy native CpuThreadPool and CpuDecodeArena handles."""
        if self._closed:
            return
        self._closed = True
        if self.arena_ptr:
            ptr = self.arena_ptr
            self.arena_ptr = 0
            try:
                cpu_arena_destroy(ptr)
            except Exception:
                pass
        if self.pool_ptr:
            ptr = self.pool_ptr
            self.pool_ptr = 0
            try:
                cpu_pool_destroy(ptr)
            except Exception:
                pass

    def __enter__(self) -> CpuFastDecodeRunner:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _embed_lookup(self, ids: np.ndarray) -> np.ndarray:
        if self._embed_weight is not None:
            return np.ascontiguousarray(self._embed_weight[ids], dtype=np.float32)
        assert self._embed_fallback is not None
        with torch.no_grad():
            t = torch.from_numpy(ids.astype(np.int64, copy=False))
            out = self._embed_fallback(t).detach().to(device="cpu", dtype=torch.float32).numpy()
        return np.ascontiguousarray(out, dtype=np.float32)

    def _compute_logits(self, normed: np.ndarray) -> np.ndarray:
        m = int(normed.shape[0])
        if self._lm_head_kind in ("ih4_r8", "ih4_u7"):
            assert (
                self._lm_head_r8 is not None
                and self._lm_head_ts is not None
                and self._lm_head_signs is not None
                and self._lm_head_meta is not None
            )
            bits, depth, a0, a1, inv_scale, sub = self._lm_head_meta
            x_i16, x_sc, x_sum = cpu_fwht_quant_i16_xsum(normed, self._lm_head_signs, subspace_dim=sub)
            if self._lm_head_kind == "ih4_u7":
                logits = ih4_cpu_gemv_u7(
                    self._lm_head_r8,
                    self._lm_head_ts,
                    x_i16,
                    x_sc,
                    x_sum,
                    out_n=self.vocab_size,
                    in_k=self.hidden_dim,
                    bits=bits,
                    trellis_depth=depth,
                    a0=a0,
                    a1=a1,
                    inv_scale=inv_scale,
                    subspace_dim=sub,
                    pool_ptr=self.pool_ptr,
                    luts=self._lm_head_u7_luts,
                )
            else:
                logits = ih4_cpu_gemv_r8(
                    self._lm_head_r8,
                    self._lm_head_ts,
                    x_i16,
                    x_sc,
                    x_sum,
                    out_n=self.vocab_size,
                    in_k=self.hidden_dim,
                    bits=bits,
                    trellis_depth=depth,
                    a0=a0,
                    a1=a1,
                    inv_scale=inv_scale,
                    subspace_dim=sub,
                    pool_ptr=self.pool_ptr,
                )
            if self._lm_head_bias is not None:
                logits += self._lm_head_bias
            return logits
        if self._lm_head_kind == "dense_f32":
            if self.has_mojo_norm_head_argmax and self._lm_head_w is not None:
                logits_out, _ = self._fused_norm_head_argmax(
                    normed, apply_norm=False, return_logits=True, return_argmax=False
                )
                assert logits_out is not None
                return logits_out
            if self._lm_head_w_t is None:
                assert self._lm_head_w is not None
                self._lm_head_w_t = np.ascontiguousarray(self._lm_head_w.T)
                self._buffers.append(self._lm_head_w_t)
            logits = np.ascontiguousarray(normed @ self._lm_head_w_t, dtype=np.float32)
            if self._lm_head_bias is not None:
                logits += self._lm_head_bias
            return logits
        assert self._lm_head_mod is not None
        with torch.no_grad():
            out = self._lm_head_mod(torch.from_numpy(normed)).detach().to(
                device="cpu", dtype=torch.float32
            ).numpy()
        return np.ascontiguousarray(out.reshape(m, -1), dtype=np.float32)

    @property
    def has_mojo_norm_head_argmax(self) -> bool:
        return bool(self._lib is not None and hasattr(self._lib, "mate_cpu_norm_head_argmax_f32"))

    def _fused_norm_head_argmax(
        self,
        hidden: np.ndarray,
        *,
        apply_norm: bool = True,
        return_logits: bool = True,
        return_argmax: bool = False,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        assert self._lm_head_w is not None
        return cpu_norm_head_argmax_f32(
            hidden,
            self._final_norm_w if apply_norm else None,
            self._lm_head_w,
            lm_head_bias=self._lm_head_bias,
            rms_eps=self.rms_eps,
            weight_offset=self.weight_offset,
            softcap=0.0,
            num_threads=self.num_threads,
            return_logits=return_logits,
            return_argmax=return_argmax,
            lib=self._lib,
            use_mojo=True,
        )

    def forward_tokens(
        self,
        token_ids: np.ndarray | Sequence[int] | torch.Tensor,
        pos: int,
        last_only: bool = False,
    ) -> np.ndarray:
        """Run embedding + all Transformer layers in Mojo + final RMSNorm + lm_head.

        When last_only=True, computes final RMSNorm and lm_head only on the final token
        and returns shape (1, vocab_size). Otherwise returns shape (M, vocab_size).
        """
        if self._closed:
            raise RuntimeError("CpuFastDecodeRunner has been closed")
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
        else:
            ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        m = int(ids.shape[0])
        if m == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        if pos < 0 or pos + m > self.max_seq_len:
            raise ValueError(f"token range [{pos}, {pos + m}) exceeds max_seq_len={self.max_seq_len}")

        hidden = self._embed_lookup(ids)
        if self._is_hrq:
            assert self._cos_cache is not None and self._sin_cache is not None
            fused_lm = self._lm_head_kind == "hrq"
            eff_last_only = bool(last_only and m > 1)
            logits_out: np.ndarray | None = None
            if fused_lm:
                assert (
                    self._lm_head_r8 is not None
                    and self._lm_head_ts is not None
                    and self._lm_head_signs is not None
                )
                out_rows = 1 if eff_last_only else m
                logits_out = np.empty((out_rows, self.vocab_size), dtype=np.float32)
                lm_fmt = self._lm_head_hrq_fmt
                lm_vocab = self.vocab_size
                lm_packed_ptr = np_ptr(self._lm_head_r8)
                lm_scales_ptr = np_ptr(self._lm_head_ts)
                lm_signs_ptr = np_ptr(self._lm_head_signs)
                logits_ptr = np_ptr(logits_out)
            else:
                lm_fmt = 0
                lm_vocab = 0
                lm_packed_ptr = 0
                lm_scales_ptr = 0
                lm_signs_ptr = 0
                logits_ptr = 0

            cpu_forward_layers_hrq_m(
                np_ptr(hidden),
                m,
                self.num_layers,
                self.hidden_dim,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.inter_dim,
                int(pos),
                self.max_seq_len,
                float(self.rms_eps),
                self._has_qk_norm,
                self.kv_bits,
                self._hrq_qkv_fmt,
                self._hrq_o_fmt,
                self._hrq_gu_fmt,
                self._hrq_down_fmt,
                np_ptr(self._in_norm_w_ptrs),
                np_ptr(self._post_norm_w_ptrs),
                np_ptr(self._q_norm_w_ptrs),
                np_ptr(self._k_norm_w_ptrs),
                np_ptr(self._qkv_r8_ptrs),
                np_ptr(self._qkv_ts_ptrs),
                np_ptr(self._qkv_signs_ptrs),
                np_ptr(self._o_r8_ptrs),
                np_ptr(self._o_ts_ptrs),
                np_ptr(self._o_signs_ptrs),
                np_ptr(self._gu_r8_ptrs),
                np_ptr(self._gu_ts_ptrs),
                np_ptr(self._gu_signs_ptrs),
                np_ptr(self._down_r8_ptrs),
                np_ptr(self._down_ts_ptrs),
                np_ptr(self._down_signs_ptrs),
                np_ptr(self._kv_k_packed_ptrs),
                np_ptr(self._kv_k_scales_ptrs),
                np_ptr(self._kv_v_packed_ptrs),
                np_ptr(self._kv_v_scales_ptrs),
                np_ptr(self._cos_cache),
                np_ptr(self._sin_cache),
                np_ptr(self._final_norm_w),
                lm_fmt,
                lm_vocab,
                lm_packed_ptr,
                lm_scales_ptr,
                lm_signs_ptr,
                logits_ptr,
                eff_last_only,
                self.num_threads,
            )
            self.seq_len = pos + m
            if logits_out is not None:
                return logits_out
            # Mojo already applied final RMSNorm in-place onto hidden.
            if eff_last_only:
                return self._compute_logits(np.ascontiguousarray(hidden[-1:], dtype=np.float32))
            return self._compute_logits(hidden)
        else:
            layer_args = (
                np_ptr(hidden),
                np_ptr(self._in_norm_w_ptrs),
                np_ptr(self._post_norm_w_ptrs),
                np_ptr(self._q_norm_w_ptrs),
                np_ptr(self._k_norm_w_ptrs),
                np_ptr(self._qkv_r8_ptrs),
                np_ptr(self._qkv_ts_ptrs),
                np_ptr(self._qkv_signs_ptrs),
                np_ptr(self._qkv_bias_ptrs),
                np_ptr(self._o_r8_ptrs),
                np_ptr(self._o_ts_ptrs),
                np_ptr(self._o_signs_ptrs),
                np_ptr(self._o_bias_ptrs),
                np_ptr(self._gu_r8_ptrs),
                np_ptr(self._gu_ts_ptrs),
                np_ptr(self._gu_signs_ptrs),
                np_ptr(self._gu_bias_ptrs),
                np_ptr(self._down_r8_ptrs),
                np_ptr(self._down_ts_ptrs),
                np_ptr(self._down_signs_ptrs),
                np_ptr(self._down_bias_ptrs),
                np_ptr(self._kv_k_packed_ptrs),
                np_ptr(self._kv_k_scales_ptrs),
                np_ptr(self._kv_v_packed_ptrs),
                np_ptr(self._kv_v_scales_ptrs),
                np_ptr(self._layer_bits),
                np_ptr(self._cos_cache) if self._cos_cache is not None else 0,
                np_ptr(self._sin_cache) if self._sin_cache is not None else 0,
                self.num_layers,
                m,
                int(pos),
                self.max_seq_len,
                self.hidden_dim,
                self.q_dim,
                self.kv_dim,
                self.inter_dim,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.rope_dim,
                int(self.bits),
                self.trellis_depth,
                self.a0,
                self.a1,
                float(self.inv_scale),
                self.subspace_dim,
                self.o_subspace_dim,
                self.down_subspace_dim,
                float(self.rms_eps),
                float(self.rope_theta),
                1 if self.rope_interleaved else 0,
                float(self.weight_offset),
                self.pool_ptr,
                self.arena_ptr,
            )
            if self.use_u7_lut:
                assert self._u7_luts is not None
                q2_lut, p3_lut, p4_lut = self._u7_luts
                self._lib.mate_cpu_forward_layers_u7_m(
                    *layer_args,
                    np_ptr(q2_lut),
                    np_ptr(p3_lut),
                    np_ptr(p4_lut),
                )
            else:
                self._lib.mate_cpu_forward_layers_m(*layer_args)
            self.seq_len = pos + m

        if self._lm_head_kind == "dense_f32" and self.has_mojo_norm_head_argmax and self._lm_head_w is not None:
            target_h = np.ascontiguousarray(hidden[-1:], dtype=np.float32) if (last_only and m > 1) else hidden
            logits_out, _ = self._fused_norm_head_argmax(
                target_h, apply_norm=True, return_logits=True, return_argmax=False
            )
            assert logits_out is not None
            return logits_out

        if last_only and m > 1:
            last_h = np.ascontiguousarray(hidden[-1:], dtype=np.float32)
            normed = np.empty_like(last_h)
            self._lib.mate_cpu_rmsnorm_f32(
                np_ptr(last_h),
                np_ptr(self._final_norm_w),
                np_ptr(normed),
                1,
                self.hidden_dim,
                float(self.rms_eps),
                float(self.weight_offset),
            )
            return self._compute_logits(normed)

        normed = np.empty_like(hidden)
        self._lib.mate_cpu_rmsnorm_f32(
            np_ptr(hidden),
            np_ptr(self._final_norm_w),
            np_ptr(normed),
            m,
            self.hidden_dim,
            float(self.rms_eps),
            float(self.weight_offset),
        )
        return self._compute_logits(normed)

    def prefill(
        self,
        input_ids: np.ndarray | Sequence[int] | torch.Tensor,
        last_only: bool = True,
    ) -> Any:
        """Reset KV cache and run prefill from pos=0."""
        self.reset()
        out = self.forward_tokens(input_ids, pos=0, last_only=last_only)
        if isinstance(input_ids, torch.Tensor):
            return torch.from_numpy(out)
        return out

    def decode_step(
        self,
        token_id: int,
        pos: int | None = None,
    ) -> np.ndarray:
        """Run a single M=1 autoregressive decode step at pos (default: current seq_len)."""
        p = self.seq_len if pos is None else int(pos)
        return self.forward_tokens(np.array([int(token_id)], dtype=np.int64), pos=p, last_only=False)

    def decode_one(
        self,
        token_ids: int | np.ndarray | Sequence[int] | torch.Tensor,
        pos: int | None = None,
    ) -> Any:
        """Run a single decode step (EngineStepBackend interface)."""
        p = self.seq_len if pos is None else int(pos)
        if isinstance(token_ids, torch.Tensor):
            out = self.forward_tokens(token_ids, pos=p, last_only=False)
            return torch.from_numpy(out)
        if isinstance(token_ids, (int, np.integer)):
            return self.forward_tokens(np.array([int(token_ids)], dtype=np.int64), pos=p, last_only=False)
        return self.forward_tokens(token_ids, pos=p, last_only=False)

    def step(
        self,
        token_ids: int | np.ndarray | Sequence[int] | torch.Tensor,
        pos: int | None = None,
        last_only: bool = False,
    ) -> np.ndarray:
        """Run 1 or M tokens at pos (default: current seq_len)."""
        p = self.seq_len if pos is None else int(pos)
        if isinstance(token_ids, (int, np.integer)):
            ids: np.ndarray | Sequence[int] | torch.Tensor = np.array([int(token_ids)], dtype=np.int64)
        else:
            ids = token_ids
        return self.forward_tokens(ids, pos=p, last_only=last_only)

    def verify_tokens(
        self,
        token_ids: np.ndarray | Sequence[int] | torch.Tensor,
        start_pos: int | None = None,
        ancestor_mask: torch.Tensor | None = None,
        *,
        pos: int | None = None,
    ) -> Any:
        """Run a multi-token speculative verification batch returning all M logit rows."""
        _ = ancestor_mask
        p_arg = start_pos if start_pos is not None else pos
        p = self.seq_len if p_arg is None else int(p_arg)
        out = self.forward_tokens(token_ids, pos=p, last_only=False)
        if isinstance(token_ids, torch.Tensor):
            t = torch.from_numpy(out)
            return t.unsqueeze(0) if token_ids.ndim == 2 else t
        return out

    def _argmax_row(self, row: np.ndarray) -> int:
        row_c = np.ascontiguousarray(row, dtype=np.float32)
        return int(self._lib.mate_cpu_argmax_f32(np_ptr(row_c), int(row_c.size)))

    def generate(
        self,
        prompt_ids: np.ndarray | Sequence[int] | torch.Tensor,
        max_new_tokens: int = 64,
        use_suffix_spec: bool = True,
        max_draft: int = 4,
        eos_token_id: int | Sequence[int] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_match_len: int = 2,
        speculator: Any | None = None,
    ) -> list[int]:
        """Generate up to max_new_tokens using raw M=1, zero-GIL suffix, or UnifiedSpeculatorRouter."""
        if max_new_tokens <= 0:
            return []
        if isinstance(prompt_ids, torch.Tensor):
            prompt_arr = prompt_ids.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
        else:
            prompt_arr = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        p_len = int(prompt_arr.shape[0])
        if p_len == 0:
            raise ValueError("prompt_ids must be non-empty")

        self.reset()
        logits = self.forward_tokens(prompt_arr, pos=0, last_only=True)
        if temperature <= 0.0:
            cur_tok = self._argmax_row(logits[-1])
        else:
            cur_tok = _sample_next_token(torch.from_numpy(logits[-1]), temperature, top_p)

        generated: list[int] = [cur_tok]
        if _is_eos(cur_tok, eos_token_id) or len(generated) >= max_new_tokens:
            return generated

        history = np.empty((p_len + max_new_tokens + 8,), dtype=np.int32)
        history[:p_len] = prompt_arr.astype(np.int32)
        history[p_len] = np.int32(cur_tok)
        hist_len = p_len + 1
        pos = p_len

        is_routed_spec = bool(
            speculator is not None
            and hasattr(speculator, "propose_route")
            and hasattr(speculator, "verify_and_update")
        )
        if speculator is not None:
            speculator.reset()
            speculator.observe_tokens([int(t) for t in history[:hist_len].tolist()])
            if is_routed_spec and hasattr(speculator, "observe_logits"):
                speculator.observe_logits([int(prompt_arr[-1])], torch.from_numpy(logits[-1:]))

        eff_spec = bool(
            (speculator is not None or (use_suffix_spec and temperature <= 0.0))
            and max_draft >= 1
            and self.m_max >= 2
        )
        draft_cap = min(int(max_draft), self.m_max - 1) if eff_spec else 0

        while len(generated) < max_new_tokens and pos < self.max_seq_len:
            rem_space = self.max_seq_len - pos
            rem_tokens = max_new_tokens - len(generated)
            routed_prop: Any = None
            if eff_spec and rem_space >= 2 and rem_tokens >= 2:
                k_cap = min(draft_cap, rem_space - 1, rem_tokens - 1)
                if is_routed_spec:
                    routed_prop = speculator.propose_route(
                        last_token=cur_tok,
                        max_k=k_cap,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        use_tree=False,
                    )
                    draft = np.asarray(routed_prop.draft_tokens, dtype=np.int32)
                elif speculator is not None:
                    d_list, _ = speculator.propose(cur_tok, k_cap)
                    draft = np.asarray(d_list, dtype=np.int32)
                else:
                    draft = _zero_gil_suffix_propose(
                        history[:hist_len], max_draft=k_cap, min_match_len=min_match_len
                    )
            else:
                draft = np.empty((0,), dtype=np.int32)

            if draft.size == 0:
                step_logits = self.forward_tokens(np.array([cur_tok], dtype=np.int64), pos=pos)
                if is_routed_spec and hasattr(speculator, "observe_logits"):
                    speculator.observe_logits([cur_tok], torch.from_numpy(step_logits[:1]))
                if temperature <= 0.0:
                    nxt = self._argmax_row(step_logits[0])
                else:
                    nxt = _sample_next_token(torch.from_numpy(step_logits[0]), temperature, top_p)
                pos += 1
                cur_tok = nxt
                generated.append(cur_tok)
                history[hist_len] = np.int32(cur_tok)
                hist_len += 1
                if speculator is not None:
                    speculator.observe_tokens([cur_tok])
                if _is_eos(cur_tok, eos_token_id):
                    break
                continue

            # Multi-token speculative verify pass: [cur_tok, d_0, ..., d_{K-1}] at [pos .. pos+K].
            m_batch = 1 + int(draft.size)
            batch_ids = np.empty((m_batch,), dtype=np.int64)
            batch_ids[0] = cur_tok
            batch_ids[1:] = draft.astype(np.int64)
            ver_logits = self.forward_tokens(batch_ids, pos=pos)

            if is_routed_spec and routed_prop is not None:
                ver_t = torch.from_numpy(ver_logits)
                ver = speculator.verify_and_update(
                    routed_prop,
                    ver_t,
                    target_kv_len_before=pos,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    anchor_token=cur_tok,
                )
                pos = pos + 1 + ver.n_accepted
                self.seq_len = pos
                cur_tok = ver.next_token
                committed: list[int] = []
                hit_eos = False
                for tok in ver.emitted_tokens:
                    generated.append(tok)
                    history[hist_len] = np.int32(tok)
                    hist_len += 1
                    committed.append(tok)
                    if _is_eos(tok, eos_token_id) or len(generated) >= max_new_tokens:
                        hit_eos = True
                        break
                if committed:
                    speculator.observe_tokens(committed)
                if hit_eos:
                    break
                continue

            accepted = 0
            hit_eos = False
            all_matched = True
            for k in range(int(draft.size)):
                pred = self._argmax_row(ver_logits[k])
                if pred == int(draft[k]):
                    accepted += 1
                    generated.append(pred)
                    history[hist_len] = np.int32(pred)
                    hist_len += 1
                    if _is_eos(pred, eos_token_id) or len(generated) >= max_new_tokens:
                        hit_eos = True
                        all_matched = False
                        pos += accepted
                        self.seq_len = pos
                        break
                else:
                    # Emit corrected token at mismatch position and advance pos past cur_tok + accepted.
                    generated.append(pred)
                    history[hist_len] = np.int32(pred)
                    hist_len += 1
                    cur_tok = pred
                    pos += accepted + 1
                    self.seq_len = pos
                    all_matched = False
                    if _is_eos(pred, eos_token_id) or len(generated) >= max_new_tokens:
                        hit_eos = True
                    break

            if hit_eos:
                if speculator is not None:
                    speculator.on_verify(accepted, pos)
                break

            if all_matched:
                # All draft tokens accepted; emit bonus token from final position.
                bonus = self._argmax_row(ver_logits[m_batch - 1])
                pos += m_batch
                self.seq_len = pos
                cur_tok = bonus
                generated.append(cur_tok)
                history[hist_len] = np.int32(cur_tok)
                hist_len += 1
                if speculator is not None:
                    speculator.on_verify(accepted, pos)
                    speculator.observe_tokens([int(x) for x in draft.tolist()] + [cur_tok])
                if _is_eos(cur_tok, eos_token_id):
                    break
            elif speculator is not None:
                speculator.on_verify(accepted, pos)
                speculator.observe_tokens([int(x) for x in draft[:accepted].tolist()] + [cur_tok])

        return generated


# Frontier Pure-CPU Decode Primitives, Mojo C-ABI Dispatch & Reference Fallbacks

FRONTIER_MIXER_ATTN = 0
FRONTIER_MIXER_INKLING = 1
FRONTIER_MIXER_GDN = 2
FRONTIER_MIXER_QSA = 3

FRONTIER_FFN_DENSE = 0
FRONTIER_FFN_MOE = 1

FRONTIER_RES_STANDARD = 0
FRONTIER_RES_INKLING_LOOP = 1
FRONTIER_RES_HYPER_GR4 = 2

FRONTIER_DESC_STRIDE = 64
FRONTIER_F32_STRIDE = 10

HRQ_ACT_SILU = 0
HRQ_ACT_GELU = 1
HRQ_ACT_SITU = 2
HRQ_ACT_SITU_TANH = 3


def _zero_gil_suffix_propose(
    history: np.ndarray,
    max_draft: int = 4,
    min_match_len: int = 1,
) -> np.ndarray:
    """Draft up to max_draft tokens via zero-GIL Mojo cpu_suffix_propose with fallback."""
    if max_draft <= 0 or history.size < max(2, int(min_match_len) + 1):
        return np.empty((0,), dtype=np.int32)
    h_c = np.ascontiguousarray(history, dtype=np.int32).reshape(-1)
    try:
        draft = cpu_suffix_propose(h_c, max_draft=int(max_draft))
        if draft.size > 0 or int(min_match_len) <= 1:
            return draft
    except Exception:
        pass
    try:
        return cpu_suffix_speculate(h_c, max_draft=int(max_draft), min_match_len=max(1, int(min_match_len)))
    except Exception:
        return np.empty((0,), dtype=np.int32)


def _configure_frontier_lib(lib: Any) -> None:
    """Attach ctypes signatures for frontier CPU decode symbols if exported by lib."""
    if lib is None or getattr(lib, "_mate_frontier_configured", False):
        return
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    f32 = ctypes.c_float

    if hasattr(lib, "mate_cpu_inkling_dyn_conv4"):
        lib.mate_cpu_inkling_dyn_conv4.argtypes = [
            vp, vp, vp, vp, i64, i64, vp,
            i32, i32, i32, i32, i32, i32,
        ]
        lib.mate_cpu_inkling_dyn_conv4.restype = i32

    if hasattr(lib, "mate_cpu_inkling_attn_m"):
        lib.mate_cpu_inkling_attn_m.argtypes = [
            vp, i64, i64, i64, i64, i64, i64, i64, i64, vp,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            f32, f32, f32, f32, f32, i32, f32, i32,
        ]
        lib.mate_cpu_inkling_attn_m.restype = i32

    if hasattr(lib, "mate_cpu_inkling_loop_ctrl"):
        lib.mate_cpu_inkling_loop_ctrl.argtypes = [
            i64, i64, i64, i64, i64, i64, i64, i64, i64,
            i64, i64, i64, i64, i64, i64, i64, i64,
            i32, i32, i32, i32, i32, i32, f32, f32,
        ]
        lib.mate_cpu_inkling_loop_ctrl.restype = i32

    if hasattr(lib, "mate_cpu_gdn_step_m"):
        lib.mate_cpu_gdn_step_m.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, vp,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, i32,
        ]
        lib.mate_cpu_gdn_step_m.restype = i32

    if hasattr(lib, "mate_cpu_moe_route_and_ffn_m"):
        lib.mate_cpu_moe_route_and_ffn_m.argtypes = [
            vp, i64, i64, i64,
            i64, i64, i64, i64, i64, i64,
            i64, i64, i64, i64, i64, i64, i64,
            vp, i64, i64,
            i32, i32, i32, i32, i32, i32, i32, i32, f32, i32, i32, f32, f32, i32,
        ]
        lib.mate_cpu_moe_route_and_ffn_m.restype = i32

    if hasattr(lib, "mate_cpu_forward_frontier_layers_m"):
        lib.mate_cpu_forward_frontier_layers_m.argtypes = [
            vp, i64, vp, vp, vp, vp, i64,
        ]
        lib.mate_cpu_forward_frontier_layers_m.restype = i32

    if hasattr(lib, "mate_cpu_norm_head_argmax_f32"):
        lib.mate_cpu_norm_head_argmax_f32.argtypes = [
            vp, i64, vp, i64, i64, i64,
            i32, i32, i32, f32, f32, f32, i32,
        ]
        lib.mate_cpu_norm_head_argmax_f32.restype = i32

    if hasattr(lib, "mate_cpu_decode_step_fused"):
        lib.mate_cpu_decode_step_fused.argtypes = [
            vp, i32, i64, i32, i32, i64, i32,
            vp, vp, vp, vp, vp, vp, i64,
        ]
        lib.mate_cpu_decode_step_fused.restype = i32

    try:
        setattr(lib, "_mate_frontier_configured", True)
    except Exception:
        pass


def _np_rmsnorm(x: np.ndarray, weight: np.ndarray | None, eps: float = 1e-6) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    rstd = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
    y = xf * rstd
    if weight is not None:
        y = y * np.asarray(weight, dtype=np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def cpu_norm_head_argmax_f32(
    hidden: np.ndarray,
    norm_w: np.ndarray | None,
    lm_head_w: np.ndarray,
    *,
    lm_head_bias: np.ndarray | None = None,
    rms_eps: float = 1e-6,
    weight_offset: float = 0.0,
    softcap: float = 0.0,
    num_threads: int = 0,
    return_logits: bool = True,
    return_argmax: bool = True,
    lib: Any | None = None,
    use_mojo: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fused RMSNorm + FP32 lm_head + optional softcap + greedy argmax with automatic NumPy fallback."""
    h_in = np.ascontiguousarray(hidden, dtype=np.float32)
    if h_in.ndim == 1:
        h_in = h_in.reshape(1, -1)
    m_tokens, hidden_dim = int(h_in.shape[0]), int(h_in.shape[1])
    w_in = np.ascontiguousarray(lm_head_w, dtype=np.float32)
    vocab_size = int(w_in.shape[0])

    if not return_logits and not return_argmax:
        return None, None

    eff_lib = None
    if use_mojo:
        if lib is not None:
            eff_lib = lib
        else:
            try:
                eff_lib = get_lib()
            except Exception:
                eff_lib = None
        if eff_lib is not None:
            _configure_frontier_lib(eff_lib)

    if eff_lib is not None and hasattr(eff_lib, "mate_cpu_norm_head_argmax_f32"):
        nw_c = np.ascontiguousarray(norm_w, dtype=np.float32) if norm_w is not None else None
        bias_c = np.ascontiguousarray(lm_head_bias, dtype=np.float32) if lm_head_bias is not None else None
        logits_out = np.empty((m_tokens, vocab_size), dtype=np.float32) if return_logits else None
        argmax_out = np.empty((m_tokens,), dtype=np.int32) if return_argmax else None
        rc = int(
            eff_lib.mate_cpu_norm_head_argmax_f32(
                np_ptr(h_in),
                np_ptr(nw_c) if nw_c is not None else 0,
                np_ptr(w_in),
                np_ptr(bias_c) if bias_c is not None else 0,
                np_ptr(logits_out) if logits_out is not None else 0,
                np_ptr(argmax_out) if argmax_out is not None else 0,
                m_tokens,
                hidden_dim,
                vocab_size,
                float(rms_eps),
                float(weight_offset),
                float(softcap),
                int(num_threads),
            )
        )
        if rc != 0:
            raise RuntimeError(f"mate_cpu_norm_head_argmax_f32 failed with status {rc}")
        return logits_out, argmax_out

    # Automatic pure-NumPy fallback when symbol is unavailable.
    if norm_w is not None:
        w_eff = np.asarray(norm_w, dtype=np.float32)
        if weight_offset != 0.0:
            w_eff = w_eff + np.float32(weight_offset)
        x_eff = _np_rmsnorm(h_in, w_eff, eps=rms_eps)
    else:
        x_eff = h_in
    logits_np = (x_eff @ w_in.T).astype(np.float32)
    if lm_head_bias is not None:
        logits_np = (logits_np + np.asarray(lm_head_bias, dtype=np.float32)).astype(np.float32)
    if softcap > 0.0:
        cap = np.float32(softcap)
        logits_np = (cap * np.tanh(logits_np / cap)).astype(np.float32)
    argmax_np = np.argmax(logits_np, axis=-1).astype(np.int32) if return_argmax else None
    return (np.ascontiguousarray(logits_np, dtype=np.float32) if return_logits else None), argmax_np


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    xf = np.clip(np.asarray(x, dtype=np.float32), -80.0, 80.0)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-xf))).astype(np.float32)


def _np_silu(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return (xf * _np_sigmoid(xf)).astype(np.float32)


def _np_l2_clip(x: np.ndarray, clip_val: float) -> np.ndarray:
    if clip_val <= 0.0:
        return x
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + np.float32(1e-12))
    scale = np.minimum(np.float32(1.0), np.float32(clip_val) / norm)
    return (x * scale).astype(np.float32)


def _np_f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    xf = np.ascontiguousarray(x, dtype=np.float32)
    bits = xf.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    return ((bits + bias) >> np.uint32(16)).astype(np.uint16)


def _np_bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    uc = np.ascontiguousarray(u, dtype=np.uint16)
    return (uc.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _np_apply_act_mul(
    gate: np.ndarray,
    up: np.ndarray,
    act_kind: int = HRQ_ACT_SILU,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> np.ndarray:
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    if act_kind == HRQ_ACT_SILU:
        return (_np_silu(g) * u).astype(np.float32)
    if act_kind == HRQ_ACT_GELU:
        z = np.float32(0.7978845608028654) * (g + np.float32(0.044715) * g * g * g)
        return (np.float32(0.5) * g * (np.float32(1.0) + np.tanh(z)) * u).astype(np.float32)
    gc = np.float32(gate_cap if gate_cap > 0.0 else 4.0)
    uc = np.float32(up_cap if up_cap > 0.0 else 25.0)
    if act_kind == HRQ_ACT_SITU:
        return (_np_silu(np.clip(g, -gc, gc)) * np.clip(u, -uc, uc)).astype(np.float32)
    g_c = gc * np.tanh(g / gc)
    u_c = uc * np.tanh(u / uc)
    return (_np_silu(g_c) * u_c).astype(np.float32)


def _np_inkling_dyn_conv4(
    x_in: np.ndarray,
    ring_buf: np.ndarray,
    taps: np.ndarray,
    ring_pos: np.ndarray,
    *,
    tap_mode: int = 1,
    residual: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    update_ring: bool = True,
    advance_ring_pos: bool = True,
) -> np.ndarray:
    """Exact FP32 NumPy reference for 4-tap dynamic causal conv over [M, H, D]."""
    m_tokens, n_heads, head_dim = x_in.shape
    pos0 = int(ring_pos[0])
    active_ring = ring_buf if update_ring else ring_buf.copy()
    out = np.empty((m_tokens, n_heads, head_dim), dtype=np.float32)

    for mt in range(m_tokens):
        p = pos0 + mt
        s0, s1, s2, s_cur = (p + 1) & 3, (p + 2) & 3, (p + 3) & 3, p & 3
        x_cur = x_in[mt]
        r0 = active_ring[:, s0, :]
        r1 = active_ring[:, s1, :]
        r2 = active_ring[:, s2, :]
        if tap_mode == 0:
            w = taps[mt]  # [H, 4]
            y = (
                r0 * w[:, 0:1]
                + r1 * w[:, 1:2]
                + r2 * w[:, 2:3]
                + x_cur * w[:, 3:4]
            )
        elif tap_mode == 1:
            w = taps  # [H, 4]
            y = (
                r0 * w[:, 0:1]
                + r1 * w[:, 1:2]
                + r2 * w[:, 2:3]
                + x_cur * w[:, 3:4]
            )
        elif tap_mode == 2:
            w = taps  # [H, D, 4]
            y = (
                r0 * w[:, :, 0]
                + r1 * w[:, :, 1]
                + r2 * w[:, :, 2]
                + x_cur * w[:, :, 3]
            )
        else:
            w = taps[mt]  # [H, D, 4]
            y = (
                r0 * w[:, :, 0]
                + r1 * w[:, :, 1]
                + r2 * w[:, :, 2]
                + x_cur * w[:, :, 3]
            )
        if bias is not None:
            y = y + bias
        if residual is not None:
            y = y + residual[mt]
        out[mt] = y.astype(np.float32)
        active_ring[:, s_cur, :] = x_cur

    if update_ring and advance_ring_pos:
        ring_pos[0] = np.int64(pos0 + m_tokens)
    return out


def _np_inkling_attn_m(
    q_in: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    *,
    pos_start: int,
    max_seq: int,
    attn_scale: float,
    q_rel: np.ndarray | None = None,
    rel_table: np.ndarray | None = None,
    rel_extent: int = 1024,
    rel_l2_clip: float = 8.0,
    qk_l2_clip: float = 22.627416997969522,
    rel_scale: float = -1.0,
    v_norm_eps: float = 1e-6,
    sink_logit: np.ndarray | None = None,
    attn_gate: np.ndarray | None = None,
    log_scale_n_floor: int = 8192,
    log_scale_alpha: float = 0.1,
    sliding_window: int = 0,
) -> np.ndarray:
    """Exact FP32 NumPy reference for multi-token (M=1..8) Inkling-2-Mini attention."""
    m_tokens, h_q, head_dim = q_in.shape
    h_kv = k_cache.shape[0]
    gqa = h_q // h_kv
    out = np.empty((m_tokens, h_q, head_dim), dtype=np.float32)

    for mt in range(m_tokens):
        q_pos = pos_start + mt
        seq_len_t = q_pos + 1
        t_min = max(0, seq_len_t - sliding_window) if (sliding_window > 0 and seq_len_t > sliding_window) else 0
        slots = np.arange(t_min, seq_len_t, dtype=np.int64) % max_seq

        eff_scale = attn_scale
        if log_scale_alpha != 0.0 and log_scale_n_floor > 0 and seq_len_t > log_scale_n_floor:
            eff_scale = attn_scale * (1.0 + log_scale_alpha * math.log(float(seq_len_t) / float(log_scale_n_floor)))
        eff_rel_scale = rel_scale if rel_scale >= 0.0 else eff_scale

        qf = _np_l2_clip(q_in[mt].astype(np.float32), qk_l2_clip)  # [H_q, D]
        kf = _np_l2_clip(k_cache[:, slots, :].astype(np.float32), qk_l2_clip)  # [H_kv, L, D]
        vf = v_cache[:, slots, :].astype(np.float32)  # [H_kv, L, D]
        if v_norm_eps > 0.0:
            vf = _np_rmsnorm(vf, None, eps=v_norm_eps)

        qr = None
        if q_rel is not None and rel_table is not None:
            qr = _np_l2_clip(q_rel[mt].astype(np.float32), rel_l2_clip)  # [H_q, d_rel]
            dist = np.clip(q_pos - np.arange(t_min, seq_len_t, dtype=np.int64), 0, rel_extent - 1)

        for qh in range(h_q):
            kvh = qh // gqa
            logits = (kf[kvh] @ qf[qh]) * np.float32(eff_scale)  # [L]
            if qr is not None and rel_table is not None:
                if rel_table.ndim == 2:
                    rv = rel_table[dist]
                elif rel_table.shape[0] == 1:
                    rv = rel_table[0, dist]
                elif rel_table.shape[0] == h_q:
                    rv = rel_table[qh, dist]
                else:
                    rv = rel_table[kvh, dist]
                rv = _np_l2_clip(rv.astype(np.float32), rel_l2_clip)
                logits = logits + (rv @ qr[qh]) * np.float32(eff_rel_scale)

            if sink_logit is not None:
                s_val = np.float32(sink_logit[qh])
                m_val = max(float(np.max(logits)), float(s_val))
                w_tok = np.exp(logits - np.float32(m_val))
                w_sink = math.exp(float(s_val) - m_val)
                probs = w_tok / np.float32(float(np.sum(w_tok)) + w_sink)
            else:
                m_val = float(np.max(logits))
                w_tok = np.exp(logits - np.float32(m_val))
                probs = w_tok / np.float32(max(float(np.sum(w_tok)), 1e-12))

            o_h = probs.astype(np.float32) @ vf[kvh]
            if attn_gate is not None:
                o_h = o_h * _np_sigmoid(attn_gate[mt, qh])
            out[mt, qh] = o_h

    return out


def _np_inkling_loop_ctrl(
    x_in: np.ndarray | None,
    depth_hist: np.ndarray | None,
    q_proj: np.ndarray | None,
    key_norm_w: np.ndarray | None,
    m_in: np.ndarray | None,
    w_f_down: np.ndarray | None,
    w_f_up: np.ndarray | None,
    w_g_down: np.ndarray | None,
    w_g_up: np.ndarray | None,
    b_f_down: np.ndarray | None = None,
    b_f_up: np.ndarray | None = None,
    b_g_down: np.ndarray | None = None,
    b_g_up: np.ndarray | None = None,
    out_norm_w: np.ndarray | None = None,
    concat_xm: bool = False,
    attn_scale: float = 0.0,
    rms_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Exact FP32 NumPy reference for Inkling 6-layer Block Attn Res + rank-64 cross-pass controllers."""
    if depth_hist is not None and q_proj is not None:
        m_tok, k_hist, d = depth_hist.shape
        scale = attn_scale if attn_scale > 0.0 else (1.0 / math.sqrt(float(d)))
        kn = _np_rmsnorm(depth_hist, key_norm_w, eps=rms_eps)
        logits = np.einsum("mkd,d->mk", kn, q_proj.astype(np.float32)) * np.float32(scale)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        x_eff = np.einsum("mk,mkd->md", probs.astype(np.float32), depth_hist.astype(np.float32)).astype(np.float32)
    else:
        assert x_in is not None
        x_eff = np.ascontiguousarray(x_in, dtype=np.float32)
        m_tok, d = x_eff.shape

    if m_in is None or w_f_down is None or w_f_up is None or w_g_down is None or w_g_up is None:
        y_norm = _np_rmsnorm(x_eff, out_norm_w, eps=rms_eps) if out_norm_w is not None else None
        return x_eff, None, y_norm

    n_ctrl = int(m_in.shape[1])
    y_ctrl = np.empty((m_tok, n_ctrl, d), dtype=np.float32)
    y_norm = np.empty((m_tok, n_ctrl, d), dtype=np.float32) if out_norm_w is not None else None

    for m in range(m_tok):
        xm = x_eff[m]
        for c in range(n_ctrl):
            mm = m_in[m, c].astype(np.float32)
            inp = np.concatenate([xm, mm], axis=0) if concat_xm else xm
            uf = inp @ w_f_down[c].T
            ug = inp @ w_g_down[c].T
            if b_f_down is not None:
                uf = uf + b_f_down[c]
            if b_g_down is not None:
                ug = ug + b_g_down[c]
            fv = uf @ w_f_up[c]
            gv = ug @ w_g_up[c]
            if b_f_up is not None:
                fv = fv + b_f_up[c]
            if b_g_up is not None:
                gv = gv + b_g_up[c]
            # Exact separate FP32 mul/sub/add matching non-FMA controller semantics.
            tf = np.tanh(fv.astype(np.float32)).astype(np.float32)
            tg = np.tanh(gv.astype(np.float32)).astype(np.float32)
            tx = (np.float32(1.0) - tf) * xm
            tm = tg * mm
            yc = (tx + tm).astype(np.float32)
            y_ctrl[m, c] = yc
            if y_norm is not None and out_norm_w is not None:
                nw = out_norm_w[c] if out_norm_w.ndim == 2 else out_norm_w
                y_norm[m, c] = _np_rmsnorm(yc, nw, eps=rms_eps)

    return x_eff, y_ctrl, y_norm


def _np_gdn_step_m(
    qkv_in: np.ndarray,
    z_in: np.ndarray,
    a_in: np.ndarray,
    b_in: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    norm_w: np.ndarray,
    state: np.ndarray,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_state: np.ndarray | None = None,
    conv_w: np.ndarray | None = None,
    conv_b: np.ndarray | None = None,
    conv_apply_silu: bool = True,
    state_is_bf16: bool = False,
    update_state: bool = True,
    norm_eps: float = 1e-6,
) -> np.ndarray:
    """Exact FP32/BF16 NumPy reference for M=1..8 Gated DeltaNet decode/verify."""
    m_tokens, qkv_dim = qkv_in.shape
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    rep = num_v_heads // num_k_heads

    if conv_w is not None:
        conv_k = int(conv_w.shape[1])
        hist_len = conv_k - 1
        cs = (
            conv_state.copy()
            if (conv_state is not None and not update_state)
            else (conv_state if conv_state is not None else np.zeros((qkv_dim, hist_len), dtype=np.float32))
        )
        qkv_eff = np.empty((m_tokens, qkv_dim), dtype=np.float32)
        for mt in range(m_tokens):
            x_cur = qkv_in[mt].astype(np.float32)
            val = x_cur * conv_w[:, hist_len]
            if hist_len > 0:
                val = val + np.sum(cs * conv_w[:, :hist_len], axis=1)
                if hist_len > 1:
                    cs[:, :-1] = cs[:, 1:]
                cs[:, -1] = x_cur
            if conv_b is not None:
                val = val + conv_b
            if conv_apply_silu:
                val = _np_silu(val)
            qkv_eff[mt] = val.astype(np.float32)
    else:
        qkv_eff = qkv_in.astype(np.float32)

    s_f32 = _np_bf16_u16_to_f32(state) if state_is_bf16 else state.astype(np.float32).copy()
    neg_exp_a = -np.exp(a_log.astype(np.float32))
    dt_f32 = dt_bias.astype(np.float32)
    nw_f32 = norm_w.astype(np.float32)
    out = np.empty((m_tokens, val_dim), dtype=np.float32)

    for mt in range(m_tokens):
        row = qkv_eff[mt]
        q_raw = row[:key_dim].reshape(num_k_heads, head_k_dim)
        k_raw = row[key_dim : 2 * key_dim].reshape(num_k_heads, head_k_dim)
        v = row[2 * key_dim :].reshape(num_v_heads, head_v_dim)
        q = np.repeat(q_raw, rep, axis=0)
        k = np.repeat(k_raw, rep, axis=0)

        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + np.float32(1e-6)) * np.float32(head_k_dim ** -0.5)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + np.float32(1e-6))

        xa = a_in[mt].astype(np.float32) + dt_f32
        sp = np.where(xa > 20.0, xa, np.log(np.float32(1.0) + np.exp(np.minimum(xa, 20.0)))).astype(np.float32)
        decay = np.exp(neg_exp_a * sp).astype(np.float32)
        beta = _np_sigmoid(b_in[mt].astype(np.float32))

        s_dec = s_f32 * decay[:, None, None]
        kv_mem = np.einsum("hkv,hk->hv", s_dec, k)
        delta = (v - kv_mem) * beta[:, None]
        s_f32 = s_dec + k[:, :, None] * delta[:, None, :]
        if state_is_bf16:
            s_f32 = _np_bf16_u16_to_f32(_np_f32_to_bf16_u16(s_f32))

        o = np.einsum("hkv,hk->hv", s_f32, q)
        o_norm = _np_rmsnorm(o, nw_f32, eps=norm_eps)
        z_m = z_in[mt].astype(np.float32).reshape(num_v_heads, head_v_dim)
        out[mt] = (o_norm * _np_silu(z_m)).reshape(val_dim)

    if update_state:
        if state_is_bf16:
            state[...] = _np_f32_to_bf16_u16(s_f32)
        else:
            state[...] = s_f32

    return out


def _np_moe_route_and_ffn_m(
    x_in: np.ndarray,
    *,
    router_logits: np.ndarray | None,
    router_w: np.ndarray | None,
    router_bias: np.ndarray | None,
    gate_up_ws: Sequence[np.ndarray],
    down_ws: Sequence[np.ndarray],
    top_k: int,
    routing_mode: int = 0,
    renorm: bool = True,
    route_scale: float = 1.0,
    act_kind: int = HRQ_ACT_SILU,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    shared_gu_w: np.ndarray | None = None,
    shared_down_w: np.ndarray | None = None,
    shared_gate_w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact grouped expert-centric FP32 MoE reference with deterministic ascending-ID PSR sum."""
    m_tokens, hidden = x_in.shape
    n_experts = len(gate_up_ws)
    if router_logits is not None:
        logits = np.asarray(router_logits, dtype=np.float32)
    else:
        assert router_w is not None
        logits = (x_in @ router_w.T).astype(np.float32)

    topk_ids = np.empty((m_tokens, top_k), dtype=np.int32)
    topk_w = np.empty((m_tokens, top_k), dtype=np.float32)

    for m in range(m_tokens):
        l_row = logits[m]
        if routing_mode == 0:
            sel = l_row
        else:
            sig = _np_sigmoid(l_row)
            sel = sig + router_bias.astype(np.float32) if router_bias is not None else sig
        # Deterministic top-K with smallest-ID tie-breaking.
        order = sorted(range(n_experts), key=lambda e: (-float(sel[e]), e))[:top_k]
        ids_m = np.array(order, dtype=np.int32)
        topk_ids[m] = ids_m
        if routing_mode == 0:
            if renorm:
                lv = l_row[ids_m]
                ev = np.exp(lv - np.max(lv))
                topk_w[m] = (ev / np.sum(ev)) * np.float32(route_scale)
            else:
                ev = np.exp(l_row - np.max(l_row))
                probs = ev / np.sum(ev)
                topk_w[m] = probs[ids_m] * np.float32(route_scale)
        else:
            sig = _np_sigmoid(l_row)
            g = sig[ids_m]
            if renorm:
                topk_w[m] = (g / np.float32(max(float(np.sum(g)), 1e-12))) * np.float32(route_scale)
            else:
                topk_w[m] = g * np.float32(route_scale)

    # Group jobs by ascending logical expert ID for decode-once + deterministic PSR sum.
    buckets: dict[int, list[tuple[int, float]]] = {}
    for m in range(m_tokens):
        for k in range(top_k):
            eid = int(topk_ids[m, k])
            buckets.setdefault(eid, []).append((m, float(topk_w[m, k])))

    out = np.zeros((m_tokens, hidden), dtype=np.float32)
    for eid in sorted(buckets.keys()):
        items = buckets[eid]
        tok_idx = [t for t, _ in items]
        x_grp = x_in[tok_idx]
        gu = (x_grp @ gate_up_ws[eid].T).astype(np.float32)
        inter = gu.shape[-1] // 2
        mid = _np_apply_act_mul(gu[:, :inter], gu[:, inter:], act_kind=act_kind, gate_cap=gate_cap, up_cap=up_cap)
        dn = (mid @ down_ws[eid].T).astype(np.float32)
        for j, (tok, wt) in enumerate(items):
            out[tok] = out[tok] + dn[j] * np.float32(wt)

    if shared_gu_w is not None and shared_down_w is not None:
        s_gu = (x_in @ shared_gu_w.T).astype(np.float32)
        sh_inter = s_gu.shape[-1] // 2
        s_mid = _np_apply_act_mul(
            s_gu[:, :sh_inter], s_gu[:, sh_inter:], act_kind=act_kind, gate_cap=gate_cap, up_cap=up_cap
        )
        s_dn = (s_mid @ shared_down_w.T).astype(np.float32)
        if shared_gate_w is not None:
            sg = _np_sigmoid(x_in @ shared_gate_w.astype(np.float32))[:, None]
            s_dn = s_dn * sg
        out = out + s_dn

    return out, topk_ids, topk_w


def _np_rope_apply_inplace(
    x: np.ndarray,
    cos_cache: np.ndarray,
    sin_cache: np.ndarray,
    pos_start: int,
    max_seq: int,
) -> np.ndarray:
    """Apply half-split RoPE to [M, H, D] using compact [max_seq, D/2] cos/sin tables."""
    y = x.copy()
    m_tokens, _, head_dim = y.shape
    half = head_dim // 2
    for mt in range(m_tokens):
        slot = (pos_start + mt) % max_seq
        c = cos_cache[slot][None, :]
        s = sin_cache[slot][None, :]
        x0 = y[mt, :, :half].copy()
        x1 = y[mt, :, half:].copy()
        y[mt, :, :half] = x0 * c - x1 * s
        y[mt, :, half:] = x1 * c + x0 * s
    return y


def _np_qsa_sparse_attn_m(
    q_in: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    *,
    pos_start: int,
    max_seq: int,
    attn_scale: float,
    page_size: int = 4,
    top_k_blocks: int = 512,
    n_sink_blocks: int = 4,
    n_local_blocks: int = 32,
    summary_k: np.ndarray | None = None,
) -> np.ndarray:
    """Exact causal block-sparse QSA attention reference matching Mojo _cpu_qsa_sparse_attn_m."""
    m_tokens, h_q, head_dim = q_in.shape
    h_kv = k_cache.shape[0]
    gqa = h_q // h_kv
    eff_ps = max(1, int(page_size))
    out = np.empty((m_tokens, h_q, head_dim), dtype=np.float32)

    for mt in range(m_tokens):
        q_pos = pos_start + mt
        seq_len_t = q_pos + 1
        n_blks = (seq_len_t + eff_ps - 1) // eff_ps
        for qh in range(h_q):
            kvh = qh // gqa
            q_row = q_in[mt, qh]
            if top_k_blocks > 0 and n_blks > top_k_blocks:
                selected = set(range(min(n_sink_blocks, n_blks)))
                selected.update(range(max(0, n_blks - n_local_blocks), n_blks))
                rem = top_k_blocks - len(selected)
                if rem > 0:
                    cands: list[tuple[float, int]] = []
                    for b in range(n_blks):
                        if b in selected:
                            continue
                        if summary_k is not None:
                            sc = float(np.dot(q_row, summary_k[kvh, b]))
                        else:
                            t0 = (b * eff_ps) % max_seq
                            sc = float(np.dot(q_row, k_cache[kvh, t0]))
                        cands.append((-sc, b))
                    cands.sort()
                    for _, b in cands[:rem]:
                        selected.add(b)
                blks = sorted(selected)
            else:
                blks = list(range(n_blks))

            tok_indices: list[int] = []
            for b in blks:
                t0 = b * eff_ps
                t1 = min(t0 + eff_ps, seq_len_t)
                tok_indices.extend(range(t0, t1))
            slots = np.array(tok_indices, dtype=np.int64) % max_seq
            ks = k_cache[kvh, slots].astype(np.float32)
            vs = v_cache[kvh, slots].astype(np.float32)
            scores = (ks @ q_row) * np.float32(attn_scale)
            scores = scores - np.max(scores)
            probs = np.exp(scores)
            probs = probs / np.float32(max(float(np.sum(probs)), 1e-12))
            out[mt, qh] = (probs.astype(np.float32) @ vs).astype(np.float32)

    return out


class InklingCpuDecodeRunner:
    """Pure-CPU decode and M=1..8 speculative verify runner for Inkling-2-Mini looped MoE.

    Supports arbitrary looped schedules (including full 48-visit 6 + 3x12 + 6 Inkling-2-Mini),
    non-RoPE d_rel=16 relative position bias, 4-tap dynamic causal conv, scale-less V RMSNorm,
    learned sink logits, sigmoid output gates, full-attn log length scaling, 6-layer Block
    Attention Residual + rank-64 cross-pass controllers, and grouped SiTU MoE. Dispatches to
    Mojo C-ABI kernels in libmate.so when exported, with exact FP32 NumPy fallback.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        max_seq_len: int = 512,
        m_max: int = 8,
        num_threads: int = 0,
        lib: Any | None = None,
        use_mojo: bool = True,
    ) -> None:
        if max_seq_len < 1 or not (1 <= m_max <= 8):
            raise ValueError(f"invalid InklingCpuDecodeRunner geometry: max_seq_len={max_seq_len}, m_max={m_max}")

        self.max_seq_len = int(max_seq_len)
        self.m_max = int(m_max)
        self.num_threads = int(num_threads)
        self.seq_len = 0
        self._closed = False

        if not use_mojo:
            self._lib = None
        elif lib is not None:
            self._lib = lib
        else:
            try:
                self._lib = get_lib()
            except Exception:
                self._lib = None
        _configure_frontier_lib(self._lib)

        self.hidden_dim = int(spec["hidden_dim"])
        self.h_q = int(spec["h_q"])
        self.h_kv = int(spec["h_kv"])
        self.head_dim = int(spec["head_dim"])
        self.d_rel = int(spec.get("d_rel", 16))
        self.rel_extent = int(spec.get("rel_extent", 1024))
        self.rel_l2_clip = float(spec.get("rel_l2_clip", 8.0))
        self.qk_l2_clip = float(spec.get("qk_l2_clip", 22.627416997969522))
        self.v_norm_eps = float(spec.get("v_norm_eps", 1e-6))
        self.log_scale_n_floor = int(spec.get("log_scale_n_floor", 8192))
        self.log_scale_alpha = float(spec.get("log_scale_alpha", 0.1))
        self.rms_eps = float(spec.get("rms_eps", 1e-6))
        self.final_logit_softcap = float(spec.get("final_logit_softcap", 30.0))
        self.block_res_window = int(spec.get("block_res_window", 6))
        self.gate_rank = int(spec.get("gate_rank", 64))

        self.embed_weight = np.ascontiguousarray(spec["embed_weight"], dtype=np.float32)
        self.final_norm_w = np.ascontiguousarray(spec["final_norm_w"], dtype=np.float32)
        self.lm_head_w = np.ascontiguousarray(spec["lm_head_w"], dtype=np.float32)
        self.vocab_size = int(self.lm_head_w.shape[0])

        self.physical_layers: list[dict[str, Any]] = spec["layers"]
        self.num_physical_layers = len(self.physical_layers)
        loop_cfg = spec.get("loop_config", None)
        if loop_cfg is None:
            self.visit_schedule: list[tuple[int, int]] = [(i, 0) for i in range(self.num_physical_layers)]
        else:
            c_start = int(loop_cfg["core_start"])
            c_end = int(loop_cfg["core_end"])
            n_passes = int(loop_cfg.get("num_passes", 3))
            sched: list[tuple[int, int]] = []
            for idx in range(0, c_start):
                sched.append((idx, 0))
            for p_idx in range(n_passes):
                for idx in range(c_start, c_end):
                    sched.append((idx, p_idx))
            for idx in range(c_end, self.num_physical_layers):
                sched.append((idx, 0))
            self.visit_schedule = sched

        self.num_visits = len(self.visit_schedule)
        self.controllers: dict[int, dict[str, Any]] = spec.get("controllers", {})
        self.block_res_queries: dict[int, dict[str, Any]] = spec.get("block_res_queries", {})

        # Per-visit KV caches and optional 4-tap dyn_conv4 ring buffers.
        self._k_caches: list[np.ndarray] = [
            np.zeros((self.h_kv, self.max_seq_len, self.head_dim), dtype=np.float32)
            for _ in range(self.num_visits)
        ]
        self._v_caches: list[np.ndarray] = [
            np.zeros((self.h_kv, self.max_seq_len, self.head_dim), dtype=np.float32)
            for _ in range(self.num_visits)
        ]
        self._conv_rings: list[np.ndarray] = [
            np.zeros((self.h_kv, 4, self.head_dim), dtype=np.float32)
            for _ in range(self.num_visits)
        ]
        self._conv_pos: list[np.ndarray] = [
            np.zeros((1,), dtype=np.int64)
            for _ in range(self.num_visits)
        ]

    @property
    def has_mojo_kernels(self) -> bool:
        return bool(
            self._lib is not None
            and hasattr(self._lib, "mate_cpu_inkling_attn_m")
            and hasattr(self._lib, "mate_cpu_inkling_dyn_conv4")
            and hasattr(self._lib, "mate_cpu_inkling_loop_ctrl")
            and hasattr(self._lib, "mate_cpu_moe_route_and_ffn_m")
        )

    @classmethod
    def build_synthetic_spec(
        cls,
        *,
        vocab_size: int = 64,
        hidden_dim: int = 64,
        h_q: int = 4,
        h_kv: int = 2,
        head_dim: int = 16,
        d_rel: int = 16,
        rel_extent: int = 64,
        n_experts: int = 8,
        top_k: int = 2,
        inter_dim: int = 32,
        num_physical_layers: int = 24,
        core_start: int = 6,
        core_end: int = 18,
        num_passes: int = 3,
        gate_rank: int = 64,
        block_res_window: int = 6,
        use_dyn_conv4: bool = True,
        seed: int = 2026,
    ) -> dict[str, Any]:
        """Build a reproducible Inkling-2-Mini looped MoE spec (default: 48 logical visits)."""
        rng = np.random.default_rng(seed)
        sc = 0.08
        q_dim = h_q * head_dim
        kv_dim = h_kv * head_dim
        layers: list[dict[str, Any]] = []
        for l_idx in range(num_physical_layers):
            is_swa = (l_idx % 4) != 3
            layer: dict[str, Any] = {
                "in_norm_w": np.ones((hidden_dim,), dtype=np.float32) + rng.normal(0, 0.05, hidden_dim).astype(np.float32),
                "post_norm_w": np.ones((hidden_dim,), dtype=np.float32) + rng.normal(0, 0.05, hidden_dim).astype(np.float32),
                "q_proj": (rng.standard_normal((q_dim, hidden_dim)) * sc).astype(np.float32),
                "k_proj": (rng.standard_normal((kv_dim, hidden_dim)) * sc).astype(np.float32),
                "v_proj": (rng.standard_normal((kv_dim, hidden_dim)) * sc).astype(np.float32),
                "o_proj": (rng.standard_normal((hidden_dim, q_dim)) * sc).astype(np.float32),
                "q_rel_proj": (rng.standard_normal((h_q * d_rel, hidden_dim)) * sc).astype(np.float32),
                "rel_table": (rng.standard_normal((rel_extent, d_rel)) * 0.2).astype(np.float32),
                "sink_logit": (rng.standard_normal((h_q,)) * 0.3).astype(np.float32),
                "attn_gate_proj": (rng.standard_normal((q_dim, hidden_dim)) * sc).astype(np.float32),
                "sliding_window": 32 if is_swa else 0,
                "dyn_conv_taps": (
                    (rng.standard_normal((h_kv, 4)) * 0.25 + np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)
                    if use_dyn_conv4
                    else None
                ),
                "router_w": (rng.standard_normal((n_experts, hidden_dim)) * 0.15).astype(np.float32),
                "router_bias": (rng.standard_normal((n_experts,)) * 0.05).astype(np.float32),
                "route_scale": 2.0,
                "top_k": top_k,
                "act_kind": HRQ_ACT_SITU,
                "gate_cap": 4.0,
                "up_cap": 25.0,
                "experts_gu": [
                    (rng.standard_normal((2 * inter_dim, hidden_dim)) * sc).astype(np.float32)
                    for _ in range(n_experts)
                ],
                "experts_dn": [
                    (rng.standard_normal((hidden_dim, inter_dim)) * sc).astype(np.float32)
                    for _ in range(n_experts)
                ],
            }
            layers.append(layer)

        # Rank-64 cross-pass controllers for passes 1 and 2 (0-indexed: pass 2 & pass 3).
        controllers: dict[int, dict[str, Any]] = {}
        for p_idx in range(1, num_passes):
            controllers[p_idx] = {
                "w_f_down": (rng.standard_normal((4, gate_rank, hidden_dim)) * 0.05).astype(np.float32),
                "w_f_up": (rng.standard_normal((4, gate_rank, hidden_dim)) * 0.05).astype(np.float32),
                "w_g_down": (rng.standard_normal((4, gate_rank, hidden_dim)) * 0.05).astype(np.float32),
                "w_g_up": (rng.standard_normal((4, gate_rank, hidden_dim)) * 0.05).astype(np.float32),
                "b_f_down": np.zeros((4, gate_rank), dtype=np.float32),
                "b_f_up": np.zeros((4, hidden_dim), dtype=np.float32),
                "b_g_down": np.zeros((4, gate_rank), dtype=np.float32),
                "b_g_up": np.zeros((4, hidden_dim), dtype=np.float32),
                "concat_xm": False,
            }

        block_res_queries: dict[int, dict[str, Any]] = {}
        total_visits = core_start + num_passes * (core_end - core_start) + (num_physical_layers - core_end)
        for v_idx in range(block_res_window, total_visits, block_res_window):
            block_res_queries[v_idx] = {
                "q_proj": (rng.standard_normal((hidden_dim,)) * 0.1).astype(np.float32),
                "key_norm_w": np.ones((hidden_dim,), dtype=np.float32),
            }

        return {
            "vocab_size": vocab_size,
            "hidden_dim": hidden_dim,
            "h_q": h_q,
            "h_kv": h_kv,
            "head_dim": head_dim,
            "d_rel": d_rel,
            "rel_extent": rel_extent,
            "rel_l2_clip": 8.0,
            "qk_l2_clip": 22.627416997969522,
            "v_norm_eps": 1e-6,
            "log_scale_n_floor": 8192,
            "log_scale_alpha": 0.1,
            "rms_eps": 1e-6,
            "final_logit_softcap": 30.0,
            "block_res_window": block_res_window,
            "gate_rank": gate_rank,
            "embed_weight": (rng.standard_normal((vocab_size, hidden_dim)) * 0.25).astype(np.float32),
            "final_norm_w": np.ones((hidden_dim,), dtype=np.float32),
            "lm_head_w": (rng.standard_normal((vocab_size, hidden_dim)) * 0.25).astype(np.float32),
            "layers": layers,
            "loop_config": {
                "core_start": core_start,
                "core_end": core_end,
                "num_passes": num_passes,
            },
            "controllers": controllers,
            "block_res_queries": block_res_queries,
        }

    def reset(self) -> None:
        self.seq_len = 0
        for ring in self._conv_rings:
            ring.fill(0.0)
        for pos_arr in self._conv_pos:
            pos_arr[0] = np.int64(0)

    def crop(self, seq_len: int) -> None:
        if seq_len < 0:
            self.seq_len = max(0, self.seq_len - abs(int(seq_len)))
        else:
            self.seq_len = max(0, min(self.seq_len, int(seq_len)))

    def snapshot_state(self) -> tuple[int, list[np.ndarray], list[int]]:
        return (
            self.seq_len,
            [r.copy() for r in self._conv_rings],
            [int(p[0]) for p in self._conv_pos],
        )

    def restore_state(self, snap: tuple[int, list[np.ndarray], list[int]]) -> None:
        seq_l, rings, poses = snap
        self.seq_len = int(seq_l)
        for i, r in enumerate(rings):
            self._conv_rings[i][...] = r
            self._conv_pos[i][0] = np.int64(poses[i])

    def _run_dyn_conv4(self, visit_idx: int, k_in: np.ndarray, taps: np.ndarray, update: bool) -> np.ndarray:
        ring = self._conv_rings[visit_idx]
        rpos = self._conv_pos[visit_idx]
        if self._lib is not None and hasattr(self._lib, "mate_cpu_inkling_dyn_conv4"):
            k_c = np.ascontiguousarray(k_in, dtype=np.float32)
            t_c = np.ascontiguousarray(taps, dtype=np.float32)
            out = np.empty_like(k_c)
            rc = int(
                self._lib.mate_cpu_inkling_dyn_conv4(
                    np_ptr(k_c), np_ptr(ring), np_ptr(t_c), np_ptr(rpos),
                    0, 0, np_ptr(out),
                    int(k_c.shape[0]), int(k_c.shape[1]), int(k_c.shape[2]),
                    1, 1 if update else 0, 1 if update else 0,
                )
            )
            if rc != 0:
                raise RuntimeError(f"mate_cpu_inkling_dyn_conv4 failed with status {rc}")
            return out
        return _np_inkling_dyn_conv4(
            k_in, ring, taps, rpos, tap_mode=1, update_ring=update, advance_ring_pos=update
        )

    def _run_inkling_attn(
        self,
        visit_idx: int,
        q: np.ndarray,
        q_rel: np.ndarray,
        rel_table: np.ndarray,
        sink_logit: np.ndarray,
        attn_gate: np.ndarray,
        pos_start: int,
        sliding_window: int,
    ) -> np.ndarray:
        kc = self._k_caches[visit_idx]
        vc = self._v_caches[visit_idx]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        if self._lib is not None and hasattr(self._lib, "mate_cpu_inkling_attn_m"):
            q_c = np.ascontiguousarray(q, dtype=np.float32)
            qr_c = np.ascontiguousarray(q_rel, dtype=np.float32)
            rt_c = np.ascontiguousarray(rel_table, dtype=np.float32)
            sk_c = np.ascontiguousarray(sink_logit, dtype=np.float32)
            ag_c = np.ascontiguousarray(attn_gate, dtype=np.float32)
            out = np.empty_like(q_c)
            rel_heads = 1 if rt_c.ndim == 2 else int(rt_c.shape[0])
            rc = int(
                self._lib.mate_cpu_inkling_attn_m(
                    np_ptr(q_c), np_ptr(kc), 0, np_ptr(vc), 0,
                    np_ptr(qr_c), np_ptr(rt_c), np_ptr(sk_c), np_ptr(ag_c), np_ptr(out),
                    int(q_c.shape[0]), self.h_q, self.h_kv, self.head_dim, self.d_rel,
                    int(pos_start), self.max_seq_len, int(sliding_window),
                    int(self.rel_extent), rel_heads, 0,
                    float(scale), -1.0, float(self.qk_l2_clip), float(self.rel_l2_clip),
                    float(self.v_norm_eps), int(self.log_scale_n_floor), float(self.log_scale_alpha),
                    int(self.num_threads),
                )
            )
            if rc != 0:
                raise RuntimeError(f"mate_cpu_inkling_attn_m failed with status {rc}")
            return out
        return _np_inkling_attn_m(
            q, kc, vc,
            pos_start=pos_start, max_seq=self.max_seq_len, attn_scale=scale,
            q_rel=q_rel, rel_table=rel_table, rel_extent=self.rel_extent,
            rel_l2_clip=self.rel_l2_clip, qk_l2_clip=self.qk_l2_clip,
            v_norm_eps=self.v_norm_eps, sink_logit=sink_logit, attn_gate=attn_gate,
            log_scale_n_floor=self.log_scale_n_floor, log_scale_alpha=self.log_scale_alpha,
            sliding_window=sliding_window,
        )

    def _run_loop_ctrl(
        self,
        x_in: np.ndarray | None,
        depth_hist: np.ndarray | None,
        q_proj: np.ndarray | None,
        key_norm_w: np.ndarray | None,
        ctrl: dict[str, Any] | None,
        m_in: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if self._lib is not None and hasattr(self._lib, "mate_cpu_inkling_loop_ctrl"):
            m_tok = int(depth_hist.shape[0]) if depth_hist is not None else int(x_in.shape[0])  # type: ignore[union-attr]
            x_eff = np.empty((m_tok, self.hidden_dim), dtype=np.float32)
            x_c = np.ascontiguousarray(x_in, dtype=np.float32) if x_in is not None else None
            dh_c = np.ascontiguousarray(depth_hist, dtype=np.float32) if depth_hist is not None else None
            qp_c = np.ascontiguousarray(q_proj, dtype=np.float32) if q_proj is not None else None
            kn_c = np.ascontiguousarray(key_norm_w, dtype=np.float32) if key_norm_w is not None else None
            if ctrl is not None and m_in is not None:
                m_c = np.ascontiguousarray(m_in, dtype=np.float32)
                n_ctrl = int(m_c.shape[1])
                rank_r = int(ctrl["w_f_down"].shape[1])
                y_ctrl = np.empty((m_tok, n_ctrl, self.hidden_dim), dtype=np.float32)
                wfd = np.ascontiguousarray(ctrl["w_f_down"], dtype=np.float32)
                wfu = np.ascontiguousarray(ctrl["w_f_up"], dtype=np.float32)
                wgd = np.ascontiguousarray(ctrl["w_g_down"], dtype=np.float32)
                wgu = np.ascontiguousarray(ctrl["w_g_up"], dtype=np.float32)
                bfd = np.ascontiguousarray(ctrl["b_f_down"], dtype=np.float32)
                bfu = np.ascontiguousarray(ctrl["b_f_up"], dtype=np.float32)
                bgd = np.ascontiguousarray(ctrl["b_g_down"], dtype=np.float32)
                bgu = np.ascontiguousarray(ctrl["b_g_up"], dtype=np.float32)
                rc = int(
                    self._lib.mate_cpu_inkling_loop_ctrl(
                        np_ptr(x_c) if x_c is not None else 0,
                        np_ptr(dh_c) if dh_c is not None else 0,
                        np_ptr(qp_c) if qp_c is not None else 0,
                        np_ptr(kn_c) if kn_c is not None else 0,
                        np_ptr(m_c), np_ptr(wfd), np_ptr(wfu), np_ptr(wgd), np_ptr(wgu),
                        np_ptr(bfd), np_ptr(bfu), np_ptr(bgd), np_ptr(bgu),
                        0, np_ptr(x_eff), np_ptr(y_ctrl), 0,
                        m_tok, int(dh_c.shape[1]) if dh_c is not None else 0,
                        n_ctrl, rank_r, self.hidden_dim,
                        1 if ctrl.get("concat_xm", False) else 0,
                        0.0, float(self.rms_eps),
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"mate_cpu_inkling_loop_ctrl failed with status {rc}")
                return x_eff, y_ctrl
            rc = int(
                self._lib.mate_cpu_inkling_loop_ctrl(
                    np_ptr(x_c) if x_c is not None else 0,
                    np_ptr(dh_c) if dh_c is not None else 0,
                    np_ptr(qp_c) if qp_c is not None else 0,
                    np_ptr(kn_c) if kn_c is not None else 0,
                    0, 0, 0, 0, 0, 0, 0, 0, 0,
                    0, np_ptr(x_eff), 0, 0,
                    m_tok, int(dh_c.shape[1]) if dh_c is not None else 0,
                    0, 0, self.hidden_dim, 0, 0.0, float(self.rms_eps),
                )
            )
            if rc != 0:
                raise RuntimeError(f"mate_cpu_inkling_loop_ctrl failed with status {rc}")
            return x_eff, None

        x_eff, y_ctrl, _ = _np_inkling_loop_ctrl(
            x_in, depth_hist, q_proj, key_norm_w, m_in,
            ctrl["w_f_down"] if ctrl is not None else None,
            ctrl["w_f_up"] if ctrl is not None else None,
            ctrl["w_g_down"] if ctrl is not None else None,
            ctrl["w_g_up"] if ctrl is not None else None,
            ctrl.get("b_f_down") if ctrl is not None else None,
            ctrl.get("b_f_up") if ctrl is not None else None,
            ctrl.get("b_g_down") if ctrl is not None else None,
            ctrl.get("b_g_up") if ctrl is not None else None,
            concat_xm=bool(ctrl.get("concat_xm", False)) if ctrl is not None else False,
            rms_eps=self.rms_eps,
        )
        return x_eff, y_ctrl

    def _run_moe(self, x_norm: np.ndarray, layer: dict[str, Any]) -> np.ndarray:
        if self._lib is not None and hasattr(self._lib, "mate_cpu_moe_route_and_ffn_m"):
            x_c = np.ascontiguousarray(x_norm, dtype=np.float32)
            rw = np.ascontiguousarray(layer["router_w"], dtype=np.float32)
            rb = np.ascontiguousarray(layer["router_bias"], dtype=np.float32) if layer.get("router_bias") is not None else None
            gu_list = [np.ascontiguousarray(w, dtype=np.float32) for w in layer["experts_gu"]]
            dn_list = [np.ascontiguousarray(w, dtype=np.float32) for w in layer["experts_dn"]]
            gu_ptrs = np.array([np_ptr(w) for w in gu_list], dtype=np.int64)
            dn_ptrs = np.array([np_ptr(w) for w in dn_list], dtype=np.int64)
            inter = int(gu_list[0].shape[0] // 2)
            out = np.empty_like(x_c)
            rc = int(
                self._lib.mate_cpu_moe_route_and_ffn_m(
                    np_ptr(x_c), 0, np_ptr(rw), np_ptr(rb) if rb is not None else 0,
                    np_ptr(gu_ptrs), 0, np_ptr(dn_ptrs), 0, 0, 0,
                    0, 0, 0, 0, 0, 0, 0,
                    np_ptr(out), 0, 0,
                    int(x_c.shape[0]), self.hidden_dim, inter, 0,
                    len(gu_list), int(layer["top_k"]), 1, 1,
                    float(layer.get("route_scale", 1.0)), 0, int(layer.get("act_kind", HRQ_ACT_SITU)),
                    float(layer.get("gate_cap", 4.0)), float(layer.get("up_cap", 25.0)),
                    int(self.num_threads),
                )
            )
            if rc != 0:
                raise RuntimeError(f"mate_cpu_moe_route_and_ffn_m failed with status {rc}")
            return out
        out, _, _ = _np_moe_route_and_ffn_m(
            x_norm,
            router_logits=None,
            router_w=layer["router_w"],
            router_bias=layer.get("router_bias"),
            gate_up_ws=layer["experts_gu"],
            down_ws=layer["experts_dn"],
            top_k=int(layer["top_k"]),
            routing_mode=1,
            renorm=True,
            route_scale=float(layer.get("route_scale", 1.0)),
            act_kind=int(layer.get("act_kind", HRQ_ACT_SITU)),
            gate_cap=float(layer.get("gate_cap", 4.0)),
            up_cap=float(layer.get("up_cap", 25.0)),
        )
        return out

    def forward_tokens(
        self,
        token_ids: np.ndarray | Sequence[int] | torch.Tensor,
        pos: int,
        last_only: bool = False,
    ) -> np.ndarray:
        """Run full Inkling looped visit schedule for M=1..8 tokens at pos."""
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
        else:
            ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        m_total = int(ids.shape[0])
        if m_total == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        if pos < 0 or pos + m_total > self.max_seq_len:
            raise ValueError(f"token range [{pos}, {pos + m_total}) exceeds max_seq_len={self.max_seq_len}")

        logits_chunks: list[np.ndarray] = []
        off = 0
        while off < m_total:
            chunk = min(self.m_max, m_total - off)
            cur_ids = ids[off : off + chunk]
            cur_pos = pos + off
            hidden = np.ascontiguousarray(self.embed_weight[cur_ids], dtype=np.float32)

            depth_hist: list[np.ndarray] = [hidden.copy()]
            pass_mem: dict[int, np.ndarray] = {}

            for v_idx, (phys_idx, pass_idx) in enumerate(self.visit_schedule):
                layer = self.physical_layers[phys_idx]

                # 6-layer Block Attention Residual at window boundaries.
                if v_idx in self.block_res_queries and len(depth_hist) >= self.block_res_window:
                    br = self.block_res_queries[v_idx]
                    hist_stack = np.stack(depth_hist[-self.block_res_window :], axis=1)
                    hidden, _ = self._run_loop_ctrl(
                        None, hist_stack, br["q_proj"], br.get("key_norm_w"), None, None
                    )

                # Rank-64 cross-pass controllers on passes 2 & 3 (splitting Q/K/V/FFN inputs).
                if pass_idx > 0 and pass_idx in self.controllers and phys_idx in pass_mem:
                    m_prev = np.repeat(pass_mem[phys_idx][:, None, :], 4, axis=1)
                    hidden, y_ctrl = self._run_loop_ctrl(
                        hidden, None, None, None, self.controllers[pass_idx], m_prev
                    )
                    assert y_ctrl is not None
                    x_q_in = _np_rmsnorm(y_ctrl[:, 0, :], layer["in_norm_w"], eps=self.rms_eps)
                    x_k_in = _np_rmsnorm(y_ctrl[:, 1, :], layer["in_norm_w"], eps=self.rms_eps)
                    x_v_in = _np_rmsnorm(y_ctrl[:, 2, :], layer["in_norm_w"], eps=self.rms_eps)
                    x_g_in = x_q_in
                    ffn_ctrl_in = y_ctrl[:, 3, :]
                else:
                    x_in_norm = _np_rmsnorm(hidden, layer["in_norm_w"], eps=self.rms_eps)
                    x_q_in = x_k_in = x_v_in = x_g_in = x_in_norm
                    ffn_ctrl_in = None

                q = (x_q_in @ layer["q_proj"].T).reshape(chunk, self.h_q, self.head_dim)
                k = (x_k_in @ layer["k_proj"].T).reshape(chunk, self.h_kv, self.head_dim)
                v = (x_v_in @ layer["v_proj"].T).reshape(chunk, self.h_kv, self.head_dim)

                if layer.get("dyn_conv_taps") is not None:
                    k = self._run_dyn_conv4(v_idx, k, layer["dyn_conv_taps"], update=True)

                for mt in range(chunk):
                    slot = (cur_pos + mt) % self.max_seq_len
                    self._k_caches[v_idx][:, slot, :] = k[mt]
                    self._v_caches[v_idx][:, slot, :] = v[mt]

                q_rel = (x_q_in @ layer["q_rel_proj"].T).reshape(chunk, self.h_q, self.d_rel)
                attn_gate = (x_g_in @ layer["attn_gate_proj"].T).reshape(chunk, self.h_q, self.head_dim)

                attn_out = self._run_inkling_attn(
                    v_idx, q, q_rel, layer["rel_table"], layer["sink_logit"], attn_gate,
                    pos_start=cur_pos, sliding_window=int(layer.get("sliding_window", 0)),
                )
                o_out = (attn_out.reshape(chunk, self.h_q * self.head_dim) @ layer["o_proj"].T).astype(np.float32)
                hidden = (hidden + o_out).astype(np.float32)

                ffn_base = hidden if ffn_ctrl_in is None else (hidden + ffn_ctrl_in * np.float32(0.25))
                x_post = _np_rmsnorm(ffn_base, layer["post_norm_w"], eps=self.rms_eps)
                moe_out = self._run_moe(x_post, layer)
                hidden = (hidden + moe_out).astype(np.float32)

                pass_mem[phys_idx] = hidden.copy()
                depth_hist.append(hidden.copy())

            if not last_only or off + chunk == m_total:
                h_head = hidden[-1:] if (last_only and off + chunk == m_total) else hidden
                chunk_logits, _ = cpu_norm_head_argmax_f32(
                    h_head,
                    self.final_norm_w,
                    self.lm_head_w,
                    rms_eps=self.rms_eps,
                    softcap=self.final_logit_softcap,
                    num_threads=self.num_threads,
                    return_logits=True,
                    return_argmax=False,
                    lib=self._lib,
                    use_mojo=self._lib is not None,
                )
                assert chunk_logits is not None
                logits_chunks.append(chunk_logits)
            off += chunk

        self.seq_len = pos + m_total
        return np.ascontiguousarray(np.concatenate(logits_chunks, axis=0), dtype=np.float32)

    def prefill(self, input_ids: np.ndarray | Sequence[int] | torch.Tensor, last_only: bool = True) -> np.ndarray:
        self.reset()
        return self.forward_tokens(input_ids, pos=0, last_only=last_only)

    def decode_step(self, token_id: int, pos: int | None = None) -> np.ndarray:
        p = self.seq_len if pos is None else int(pos)
        return self.forward_tokens(np.array([int(token_id)], dtype=np.int64), pos=p, last_only=False)

    def verify_tokens(self, token_ids: np.ndarray | Sequence[int] | torch.Tensor, pos: int | None = None) -> np.ndarray:
        p = self.seq_len if pos is None else int(pos)
        return self.forward_tokens(token_ids, pos=p, last_only=False)

    def generate(
        self,
        prompt_ids: np.ndarray | Sequence[int] | torch.Tensor,
        max_new_tokens: int = 32,
        use_suffix_spec: bool = True,
        max_draft: int = 3,
        eos_token_id: int | Sequence[int] | None = None,
    ) -> list[int]:
        """Greedy generation supporting M=1 raw decode and M=1+max_draft zero-GIL suffix verify."""
        if max_new_tokens <= 0:
            return []
        prompt_arr = (
            prompt_ids.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
            if isinstance(prompt_ids, torch.Tensor)
            else np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        )
        p_len = int(prompt_arr.shape[0])
        if p_len == 0:
            raise ValueError("prompt_ids must be non-empty")

        self.reset()
        logits = self.forward_tokens(prompt_arr, pos=0, last_only=True)
        cur_tok = int(np.argmax(logits[-1]))
        generated: list[int] = [cur_tok]
        if _is_eos(cur_tok, eos_token_id) or len(generated) >= max_new_tokens:
            return generated

        history = np.empty((p_len + max_new_tokens + 8,), dtype=np.int32)
        history[:p_len] = prompt_arr.astype(np.int32)
        history[p_len] = np.int32(cur_tok)
        hist_len = p_len + 1
        pos = p_len

        eff_spec = bool(use_suffix_spec and max_draft >= 1 and self.m_max >= 2)
        draft_cap = min(int(max_draft), self.m_max - 1) if eff_spec else 0

        while len(generated) < max_new_tokens and pos < self.max_seq_len:
            rem_space = self.max_seq_len - pos
            rem_tokens = max_new_tokens - len(generated)
            if eff_spec and rem_space >= 2 and rem_tokens >= 2:
                k_cap = min(draft_cap, rem_space - 1, rem_tokens - 1)
                draft = _zero_gil_suffix_propose(history[:hist_len], max_draft=k_cap, min_match_len=1)
            else:
                draft = np.empty((0,), dtype=np.int32)

            if draft.size == 0:
                step_logits = self.forward_tokens(np.array([cur_tok], dtype=np.int64), pos=pos)
                cur_tok = int(np.argmax(step_logits[0]))
                pos += 1
                generated.append(cur_tok)
                history[hist_len] = np.int32(cur_tok)
                hist_len += 1
                if _is_eos(cur_tok, eos_token_id):
                    break
                continue

            snap_before = self.snapshot_state()
            m_batch = 1 + int(draft.size)
            batch_ids = np.empty((m_batch,), dtype=np.int64)
            batch_ids[0] = cur_tok
            batch_ids[1:] = draft.astype(np.int64)
            ver_logits = self.forward_tokens(batch_ids, pos=pos)

            accepted = 0
            hit_eos = False
            all_matched = True
            for k in range(int(draft.size)):
                pred = int(np.argmax(ver_logits[k]))
                if pred == int(draft[k]):
                    accepted += 1
                    generated.append(pred)
                    history[hist_len] = np.int32(pred)
                    hist_len += 1
                    if _is_eos(pred, eos_token_id) or len(generated) >= max_new_tokens:
                        hit_eos = True
                        all_matched = False
                        break
                else:
                    generated.append(pred)
                    history[hist_len] = np.int32(pred)
                    hist_len += 1
                    cur_tok = pred
                    all_matched = False
                    if _is_eos(pred, eos_token_id) or len(generated) >= max_new_tokens:
                        hit_eos = True
                    break

            if all_matched:
                bonus = int(np.argmax(ver_logits[m_batch - 1]))
                pos += m_batch
                self.seq_len = pos
                cur_tok = bonus
                generated.append(cur_tok)
                history[hist_len] = np.int32(cur_tok)
                hist_len += 1
                if _is_eos(cur_tok, eos_token_id):
                    break
            else:
                n_commit = accepted if hit_eos and len(generated) >= max_new_tokens else (accepted + 1)
                if n_commit < m_batch:
                    # Roll back dyn_conv4 rings to exact state after n_commit tokens.
                    self.restore_state(snap_before)
                    if n_commit > 0:
                        _ = self.forward_tokens(batch_ids[:n_commit], pos=pos, last_only=True)
                pos += n_commit
                self.seq_len = pos
                if hit_eos:
                    break

        return generated

    def memory_stats(self) -> dict[str, Any]:
        kv_bytes = int(sum(k.nbytes + v.nbytes for k, v in zip(self._k_caches, self._v_caches)))
        conv_bytes = int(sum(r.nbytes for r in self._conv_rings))
        return {
            "backend": "mojo_inkling" if self.has_mojo_kernels else "numpy_inkling_ref",
            "num_physical_layers": self.num_physical_layers,
            "num_visits": self.num_visits,
            "seq_len": self.seq_len,
            "max_seq_len": self.max_seq_len,
            "kv_bytes": kv_bytes,
            "conv_bytes": conv_bytes,
        }


class MoEHybridCpuDecodeRunner:
    """Pure-CPU decode and M=1..8 verify runner for Qwen3.8-Flash-Next (GDN + QSA + MoE + NGQ2 PLE).

    Executes arbitrary schedules of GDN (with BF16/FP32 recurrent state + causal conv1d + gated
    RMSNorm) and QSA-Sparse (page_size=4, sink + local + top-K blocks) layers paired with grouped
    decode-once MoE (with optional gated shared expert and deterministic ascending-ID PSR sum) and
    optional pre-Layer-0 / per-layer NGQ2 PLE/Engram gather. Dispatches to single-call Mojo
    mate_cpu_forward_frontier_layers_m when exported, with exact FP32 NumPy reference fallback.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        max_seq_len: int = 512,
        m_max: int = 8,
        num_threads: int = 0,
        lib: Any | None = None,
        use_mojo: bool = True,
    ) -> None:
        if max_seq_len < 1 or not (1 <= m_max <= 8):
            raise ValueError(f"invalid MoEHybridCpuDecodeRunner geometry: max_seq_len={max_seq_len}, m_max={m_max}")

        self.max_seq_len = int(max_seq_len)
        self.m_max = int(m_max)
        self.num_threads = int(num_threads)
        self.seq_len = 0

        if not use_mojo:
            self._lib = None
        elif lib is not None:
            self._lib = lib
        else:
            try:
                self._lib = get_lib()
            except Exception:
                self._lib = None
        _configure_frontier_lib(self._lib)

        self.hidden_dim = int(spec["hidden_dim"])
        self.rms_eps = float(spec.get("rms_eps", 1e-6))
        self.rope_theta = float(spec.get("rope_theta", 10000.0))
        self.embed_weight = np.ascontiguousarray(spec["embed_weight"], dtype=np.float32)
        self.final_norm_w = np.ascontiguousarray(spec["final_norm_w"], dtype=np.float32)
        self.lm_head_w = np.ascontiguousarray(spec["lm_head_w"], dtype=np.float32)
        self.vocab_size = int(self.lm_head_w.shape[0])

        self.layers: list[dict[str, Any]] = spec["layers"]
        self.num_layers = len(self.layers)

        # Optional NGQ2 / FP32 PLE/Engram table.
        self.engram_spec: dict[str, Any] | None = spec.get("engram", None)
        self.engram_scale = float(spec.get("engram_scale", 1.0))

        # Per-layer caches and states.
        self._gdn_states: list[np.ndarray | None] = []
        self._gdn_conv_states: list[np.ndarray | None] = []
        self._k_caches: list[np.ndarray | None] = []
        self._v_caches: list[np.ndarray | None] = []
        self._cos_tables: list[np.ndarray | None] = []
        self._sin_tables: list[np.ndarray | None] = []

        for layer in self.layers:
            m_kind = int(layer["mixer_kind"])
            if m_kind == FRONTIER_MIXER_GDN:
                nv = int(layer["num_v_heads"])
                dk = int(layer["head_k_dim"])
                dv = int(layer["head_v_dim"])
                is_bf16 = bool(layer.get("state_is_bf16", True))
                st = np.zeros((nv, dk, dv), dtype=np.uint16 if is_bf16 else np.float32)
                self._gdn_states.append(st)
                conv_w = layer.get("conv_w")
                if conv_w is not None and int(conv_w.shape[1]) > 1:
                    qkv_dim = int(conv_w.shape[0])
                    self._gdn_conv_states.append(
                        np.zeros((qkv_dim, int(conv_w.shape[1]) - 1), dtype=np.float32)
                    )
                else:
                    self._gdn_conv_states.append(None)
                self._k_caches.append(None)
                self._v_caches.append(None)
                self._cos_tables.append(None)
                self._sin_tables.append(None)
            else:
                h_kv = int(layer["h_kv"])
                hd = int(layer["head_dim"])
                self._gdn_states.append(None)
                self._gdn_conv_states.append(None)
                self._k_caches.append(np.zeros((h_kv, self.max_seq_len, hd), dtype=np.float32))
                self._v_caches.append(np.zeros((h_kv, self.max_seq_len, hd), dtype=np.float32))
                cos_t, sin_t = _synthesize_rope_tables(self.max_seq_len, hd, self.rope_theta)
                self._cos_tables.append(cos_t)
                self._sin_tables.append(sin_t)

        # Build reusable C-ABI descriptor tables for single-call mate_cpu_forward_frontier_layers_m.
        self._keepalive: list[np.ndarray] = []
        self._layer_descs = np.zeros((self.num_layers, FRONTIER_DESC_STRIDE), dtype=np.int64)
        self._layer_f32 = np.zeros((self.num_layers, FRONTIER_F32_STRIDE), dtype=np.float32)
        self._global_cfg = np.zeros((24,), dtype=np.int64)
        self._global_f32 = np.zeros((8,), dtype=np.float32)
        self._build_frontier_descriptors()

    def _keep(self, arr: np.ndarray) -> int:
        c = np.ascontiguousarray(arr)
        self._keepalive.append(c)
        return np_ptr(c)

    def _build_frontier_descriptors(self) -> None:
        self._global_cfg[1] = self.num_layers
        self._global_cfg[2] = self.hidden_dim
        self._global_cfg[4] = self.max_seq_len
        self._global_cfg[5] = self.num_threads
        self._global_cfg[6] = np_ptr(self.final_norm_w)
        self._global_cfg[7] = 0  # FP32 lm_head
        self._global_cfg[8] = self.vocab_size
        self._global_cfg[9] = np_ptr(self.lm_head_w)
        self._global_f32[0] = np.float32(self.rms_eps)
        self._global_f32[1] = np.float32(0.0)
        self._global_f32[2] = np.float32(self.engram_scale)

        if self.engram_spec is not None and int(self.engram_spec.get("fmt", 0)) > 0:
            eg = self.engram_spec
            self._global_cfg[13] = int(eg["fmt"])
            self._global_cfg[14] = self._keep(np.ascontiguousarray(eg["table_bytes"], dtype=np.uint8))
            self._global_cfg[15] = -1
            self._global_cfg[16] = 0
            self._global_cfg[17] = int(eg["num_rows"])
            self._global_cfg[18] = int(eg["row_dim"])
            self._global_cfg[19] = int(eg["row_stride"])
            self._global_cfg[20] = int(eg.get("tile_len", 128))
            self._global_cfg[21] = int(eg.get("trellis_depth", 10))
            a0 = int(eg.get("a0", 0x67B1)) & 0xFFFF
            a1 = int(eg.get("a1", 0x1656)) & 0xFFFF
            self._global_cfg[22] = a0 | (a1 << 16)
            lut = eg.get("lut")
            self._global_cfg[23] = self._keep(np.ascontiguousarray(lut, dtype=np.float32)) if lut is not None else 0

        for l_idx, layer in enumerate(self.layers):
            d = self._layer_descs[l_idx]
            f = self._layer_f32[l_idx]
            m_kind = int(layer["mixer_kind"])
            d[0] = m_kind
            d[1] = FRONTIER_FFN_MOE
            d[2] = FRONTIER_RES_STANDARD
            d[3] = 0  # FP32 linear mode
            d[4] = self._keep(np.ascontiguousarray(layer["in_norm_w"], dtype=np.float32))
            d[5] = self._keep(np.ascontiguousarray(layer["post_norm_w"], dtype=np.float32))

            if m_kind == FRONTIER_MIXER_GDN:
                d[6] = int(layer["num_k_heads"])
                d[7] = int(layer["num_v_heads"])
                d[8] = int(layer["head_k_dim"])
                d[9] = int(layer["head_v_dim"])
                conv_w = layer.get("conv_w")
                d[10] = int(conv_w.shape[1]) if conv_w is not None else 0
                d[11] = 1 if layer.get("state_is_bf16", True) else 0
                d[12] = self._keep(np.ascontiguousarray(layer["qkv_proj"], dtype=np.float32))
                d[15] = self._keep(np.ascontiguousarray(layer["z_proj"], dtype=np.float32))
                d[18] = self._keep(np.ascontiguousarray(layer["ab_proj"], dtype=np.float32))
                d[21] = self._keep(np.ascontiguousarray(layer["o_proj"], dtype=np.float32))
                st = self._gdn_states[l_idx]
                assert st is not None
                d[24] = np_ptr(st)
                cst = self._gdn_conv_states[l_idx]
                d[25] = np_ptr(cst) if cst is not None else 0
                d[26] = self._keep(np.ascontiguousarray(conv_w, dtype=np.float32)) if conv_w is not None else 0
                cb = layer.get("conv_b")
                d[27] = self._keep(np.ascontiguousarray(cb, dtype=np.float32)) if cb is not None else 0
                d[28] = self._keep(np.ascontiguousarray(layer["a_log"], dtype=np.float32))
                d[29] = self._keep(np.ascontiguousarray(layer["dt_bias"], dtype=np.float32))
                d[30] = self._keep(np.ascontiguousarray(layer["norm_w"], dtype=np.float32))
                d[37] = 1 if layer.get("conv_apply_silu", True) else 0
            else:
                d[6] = int(layer["h_q"])
                d[7] = int(layer["h_kv"])
                d[8] = int(layer["head_dim"])
                d[9] = 0
                d[10] = int(layer.get("top_k_blocks", 512))
                d[11] = 0
                qkv_cat = np.ascontiguousarray(
                    np.concatenate([layer["q_proj"], layer["k_proj"], layer["v_proj"]], axis=0), dtype=np.float32
                )
                d[12] = self._keep(qkv_cat)
                d[21] = self._keep(np.ascontiguousarray(layer["o_proj"], dtype=np.float32))
                kc = self._k_caches[l_idx]
                vc = self._v_caches[l_idx]
                assert kc is not None and vc is not None
                d[24] = np_ptr(kc)
                d[26] = np_ptr(vc)
                if layer.get("q_norm_w") is not None:
                    d[28] = self._keep(np.ascontiguousarray(layer["q_norm_w"], dtype=np.float32))
                if layer.get("k_norm_w") is not None:
                    d[29] = self._keep(np.ascontiguousarray(layer["k_norm_w"], dtype=np.float32))
                cos_t = self._cos_tables[l_idx]
                sin_t = self._sin_tables[l_idx]
                assert cos_t is not None and sin_t is not None
                d[30] = np_ptr(cos_t)
                d[31] = np_ptr(sin_t)
                d[37] = int(layer.get("page_size", 4))
                d[38] = int(layer.get("n_sink_blocks", 4))
                d[39] = int(layer.get("n_local_blocks", 32))
                f[0] = np.float32(1.0 / math.sqrt(float(layer["head_dim"])))

            # MoE FFN pointers.
            gu_list = [np.ascontiguousarray(w, dtype=np.float32) for w in layer["experts_gu"]]
            dn_list = [np.ascontiguousarray(w, dtype=np.float32) for w in layer["experts_dn"]]
            gu_ptrs = np.array([self._keep(w) for w in gu_list], dtype=np.int64)
            dn_ptrs = np.array([self._keep(w) for w in dn_list], dtype=np.int64)
            d[40] = int(gu_list[0].shape[0] // 2)
            d[42] = len(gu_list)
            d[43] = int(layer["top_k"])
            d[44] = int(layer.get("routing_mode", 0))
            d[45] = 1 if layer.get("renorm", True) else 0
            d[46] = int(layer.get("act_kind", HRQ_ACT_SILU))
            d[47] = self._keep(np.ascontiguousarray(layer["router_w"], dtype=np.float32))
            if layer.get("router_bias") is not None:
                d[48] = self._keep(np.ascontiguousarray(layer["router_bias"], dtype=np.float32))
            d[49] = self._keep(gu_ptrs)
            d[52] = self._keep(dn_ptrs)
            if layer.get("shared_gu") is not None and layer.get("shared_dn") is not None:
                sgu = np.ascontiguousarray(layer["shared_gu"], dtype=np.float32)
                sdn = np.ascontiguousarray(layer["shared_dn"], dtype=np.float32)
                d[41] = int(sgu.shape[0] // 2)
                d[55] = self._keep(sgu)
                d[57] = self._keep(sdn)
                if layer.get("shared_gate_w") is not None:
                    d[59] = self._keep(np.ascontiguousarray(layer["shared_gate_w"], dtype=np.float32))
            if layer.get("engram_gate_w") is not None:
                d[61] = self._keep(np.ascontiguousarray(layer["engram_gate_w"], dtype=np.float32))

            f[6] = np.float32(layer.get("route_scale", 1.0))
            f[7] = np.float32(layer.get("gate_cap", 4.0))
            f[8] = np.float32(layer.get("up_cap", 25.0))
            f[9] = np.float32(self.rms_eps)

    @property
    def has_mojo_single_call(self) -> bool:
        return bool(self._lib is not None and hasattr(self._lib, "mate_cpu_forward_frontier_layers_m"))

    @property
    def has_mojo_norm_head_argmax(self) -> bool:
        return bool(self._lib is not None and hasattr(self._lib, "mate_cpu_norm_head_argmax_f32"))

    @property
    def has_mojo_decode_step_fused(self) -> bool:
        return bool(self._lib is not None and hasattr(self._lib, "mate_cpu_decode_step_fused"))

    @classmethod
    def build_synthetic_spec(
        cls,
        *,
        vocab_size: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_k_heads: int = 2,
        num_v_heads: int = 4,
        head_k_dim: int = 16,
        head_v_dim: int = 16,
        h_q: int = 4,
        h_kv: int = 2,
        head_dim: int = 32,
        n_experts: int = 16,
        top_k: int = 4,
        inter_dim: int = 32,
        shared_inter_dim: int = 32,
        conv_kernel: int = 4,
        state_is_bf16: bool = True,
        page_size: int = 4,
        top_k_blocks: int = 4,
        n_sink_blocks: int = 1,
        n_local_blocks: int = 2,
        use_ngq2_engram: bool = True,
        seed: int = 3030,
    ) -> dict[str, Any]:
        """Build a reproducible Qwen3.8-Flash-Next hybrid GDN + QSA + MoE + NGQ2 PLE spec."""
        rng = np.random.default_rng(seed)
        sc = 0.08
        layers: list[dict[str, Any]] = []
        for l_idx in range(num_layers):
            # 3:1 GDN:QSA schedule matching Qwen3.8-Flash-Next (36 GDN + 12 QSA).
            is_qsa = ((l_idx + 1) % 4) == 0
            layer: dict[str, Any] = {
                "mixer_kind": FRONTIER_MIXER_QSA if is_qsa else FRONTIER_MIXER_GDN,
                "in_norm_w": np.ones((hidden_dim,), dtype=np.float32) + rng.normal(0, 0.04, hidden_dim).astype(np.float32),
                "post_norm_w": np.ones((hidden_dim,), dtype=np.float32) + rng.normal(0, 0.04, hidden_dim).astype(np.float32),
                "router_w": (rng.standard_normal((n_experts, hidden_dim)) * 0.15).astype(np.float32),
                "router_bias": None,
                "routing_mode": 0,
                "renorm": True,
                "route_scale": 1.0,
                "top_k": top_k,
                "act_kind": HRQ_ACT_SILU,
                "experts_gu": [
                    (rng.standard_normal((2 * inter_dim, hidden_dim)) * sc).astype(np.float32)
                    for _ in range(n_experts)
                ],
                "experts_dn": [
                    (rng.standard_normal((hidden_dim, inter_dim)) * sc).astype(np.float32)
                    for _ in range(n_experts)
                ],
                "shared_gu": (rng.standard_normal((2 * shared_inter_dim, hidden_dim)) * sc).astype(np.float32),
                "shared_dn": (rng.standard_normal((hidden_dim, shared_inter_dim)) * sc).astype(np.float32),
                "shared_gate_w": (rng.standard_normal((hidden_dim,)) * 0.1).astype(np.float32),
            }
            if is_qsa:
                q_dim = h_q * head_dim
                kv_dim = h_kv * head_dim
                layer.update(
                    {
                        "h_q": h_q,
                        "h_kv": h_kv,
                        "head_dim": head_dim,
                        "q_proj": (rng.standard_normal((q_dim, hidden_dim)) * sc).astype(np.float32),
                        "k_proj": (rng.standard_normal((kv_dim, hidden_dim)) * sc).astype(np.float32),
                        "v_proj": (rng.standard_normal((kv_dim, hidden_dim)) * sc).astype(np.float32),
                        "o_proj": (rng.standard_normal((hidden_dim, q_dim)) * sc).astype(np.float32),
                        "q_norm_w": np.ones((head_dim,), dtype=np.float32),
                        "k_norm_w": np.ones((head_dim,), dtype=np.float32),
                        "page_size": page_size,
                        "top_k_blocks": top_k_blocks,
                        "n_sink_blocks": n_sink_blocks,
                        "n_local_blocks": n_local_blocks,
                    }
                )
            else:
                qkv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
                val_dim = num_v_heads * head_v_dim
                layer.update(
                    {
                        "num_k_heads": num_k_heads,
                        "num_v_heads": num_v_heads,
                        "head_k_dim": head_k_dim,
                        "head_v_dim": head_v_dim,
                        "qkv_proj": (rng.standard_normal((qkv_dim, hidden_dim)) * sc).astype(np.float32),
                        "z_proj": (rng.standard_normal((val_dim, hidden_dim)) * sc).astype(np.float32),
                        "ab_proj": (rng.standard_normal((2 * num_v_heads, hidden_dim)) * 0.1).astype(np.float32),
                        "o_proj": (rng.standard_normal((hidden_dim, val_dim)) * sc).astype(np.float32),
                        "a_log": np.linspace(-1.8, -0.6, num_v_heads, dtype=np.float32),
                        "dt_bias": (rng.standard_normal((num_v_heads,)) * 0.1).astype(np.float32),
                        "norm_w": np.ones((head_v_dim,), dtype=np.float32),
                        "conv_w": (rng.standard_normal((qkv_dim, conv_kernel)) * 0.2).astype(np.float32),
                        "conv_b": (rng.standard_normal((qkv_dim,)) * 0.05).astype(np.float32),
                        "conv_apply_silu": True,
                        "state_is_bf16": state_is_bf16,
                    }
                )
            layers.append(layer)

        engram_spec: dict[str, Any] | None = None
        if use_ngq2_engram and hidden_dim % 128 == 0:
            raw_ple = (rng.standard_normal((vocab_size, hidden_dim)) * 0.15).astype(np.float32)
            # Use BF16 (fmt=5) or real NGQ2 (fmt=1) when engram helper is available.
            try:
                from .engram import (
                    ENGRAM_FMT_NGQ2,
                    default_ngq2_lut,
                    default_tile_len,
                    encode_ngq2_rows,
                    format_row_stride,
                )
                tl = default_tile_len(hidden_dim)
                lut = default_ngq2_lut()
                rows_u8, eg_meta = encode_ngq2_rows(
                    raw_ple, tile_len=tl, trellis_depth=10, lut_f32=lut, beam_width=1
                )
                engram_spec = {
                    "fmt": int(eg_meta["fmt"]),
                    "table_bytes": np.ascontiguousarray(rows_u8.reshape(-1), dtype=np.uint8),
                    "num_rows": int(eg_meta["num_rows"]),
                    "row_dim": int(eg_meta["row_dim"]),
                    "row_stride": int(eg_meta["row_stride"]),
                    "tile_len": int(eg_meta["tile_len"]),
                    "trellis_depth": int(eg_meta["trellis_depth"]),
                    "a0": int(eg_meta["a0"]),
                    "a1": int(eg_meta["a1"]),
                    "lut": lut,
                    "decoded_ref": None,
                }
            except Exception:
                bf16_bytes = _np_f32_to_bf16_u16(raw_ple).view(np.uint8).reshape(-1)
                engram_spec = {
                    "fmt": 5,
                    "table_bytes": np.ascontiguousarray(bf16_bytes, dtype=np.uint8),
                    "num_rows": vocab_size,
                    "row_dim": hidden_dim,
                    "row_stride": hidden_dim * 2,
                    "tile_len": 128,
                    "trellis_depth": 10,
                    "a0": 0x67B1,
                    "a1": 0x1656,
                    "lut": None,
                    "decoded_ref": _np_bf16_u16_to_f32(_np_f32_to_bf16_u16(raw_ple)),
                }

        return {
            "vocab_size": vocab_size,
            "hidden_dim": hidden_dim,
            "rms_eps": 1e-6,
            "rope_theta": 10000.0,
            "embed_weight": (rng.standard_normal((vocab_size, hidden_dim)) * 0.25).astype(np.float32),
            "final_norm_w": np.ones((hidden_dim,), dtype=np.float32),
            "lm_head_w": (rng.standard_normal((vocab_size, hidden_dim)) * 0.25).astype(np.float32),
            "layers": layers,
            "engram": engram_spec,
            "engram_scale": 0.5,
        }

    def reset(self) -> None:
        self.seq_len = 0
        for st in self._gdn_states:
            if st is not None:
                st.fill(0)
        for cst in self._gdn_conv_states:
            if cst is not None:
                cst.fill(0.0)

    def crop(self, seq_len: int) -> None:
        if seq_len < 0:
            self.seq_len = max(0, self.seq_len - abs(int(seq_len)))
        else:
            self.seq_len = max(0, min(self.seq_len, int(seq_len)))

    def snapshot_state(self) -> tuple[int, list[np.ndarray | None], list[np.ndarray | None]]:
        return (
            self.seq_len,
            [s.copy() if s is not None else None for s in self._gdn_states],
            [c.copy() if c is not None else None for c in self._gdn_conv_states],
        )

    def restore_state(self, snap: tuple[int, list[np.ndarray | None], list[np.ndarray | None]]) -> None:
        seq_l, gdn_s, conv_s = snap
        self.seq_len = int(seq_l)
        for i in range(self.num_layers):
            if gdn_s[i] is not None and self._gdn_states[i] is not None:
                self._gdn_states[i][...] = gdn_s[i]  # type: ignore[index]
            if conv_s[i] is not None and self._gdn_conv_states[i] is not None:
                self._gdn_conv_states[i][...] = conv_s[i]  # type: ignore[index]

    def _gather_engram_rows(self, ids: np.ndarray) -> np.ndarray | None:
        if self.engram_spec is None:
            return None
        eg = self.engram_spec
        if eg.get("decoded_ref") is not None:
            return np.ascontiguousarray(eg["decoded_ref"][ids], dtype=np.float32)
        from .engram import _build_signed_lut, _decode_rows_numpy_f32

        num_rows = int(eg["num_rows"])
        row_stride = int(eg["row_stride"])
        table_2d = np.ascontiguousarray(eg["table_bytes"], dtype=np.uint8).reshape(num_rows, row_stride)
        clamped = np.clip(ids.astype(np.int64, copy=False), 0, num_rows - 1)
        raw_rows = np.ascontiguousarray(table_2d[clamped], dtype=np.uint8)
        lut = eg.get("lut")
        signed_lut = _build_signed_lut(np.ascontiguousarray(lut, dtype=np.float32)) if lut is not None else None
        out = _decode_rows_numpy_f32(
            raw_rows,
            fmt=int(eg["fmt"]),
            row_dim=int(eg["row_dim"]),
            tile_len=int(eg.get("tile_len", 128)),
            trellis_depth=int(eg.get("trellis_depth", 10)),
            a0=int(eg.get("a0", 0x67B1)),
            a1=int(eg.get("a1", 0x1656)),
            signed_lut=signed_lut,
        )
        return np.ascontiguousarray(out, dtype=np.float32)

    def forward_tokens(
        self,
        token_ids: np.ndarray | Sequence[int] | torch.Tensor,
        pos: int,
        last_only: bool = False,
    ) -> np.ndarray:
        """Run all hybrid GDN + QSA + MoE + NGQ2 PLE layers for M=1..8 tokens at pos."""
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
        else:
            ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        m_total = int(ids.shape[0])
        if m_total == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        if pos < 0 or pos + m_total > self.max_seq_len:
            raise ValueError(f"token range [{pos}, {pos + m_total}) exceeds max_seq_len={self.max_seq_len}")

        logits_chunks: list[np.ndarray] = []
        off = 0
        while off < m_total:
            chunk = min(self.m_max, m_total - off)
            cur_ids = np.ascontiguousarray(ids[off : off + chunk], dtype=np.int64)
            cur_pos = pos + off
            hidden = np.ascontiguousarray(self.embed_weight[cur_ids], dtype=np.float32)
            eff_last_only = bool(last_only and (off + chunk == m_total))

            if self.has_mojo_single_call:
                self._global_cfg[0] = chunk
                self._global_cfg[3] = cur_pos
                self._global_cfg[12] = 1 if eff_last_only else 0
                out_rows = 1 if eff_last_only else chunk
                chunk_logits = np.empty((out_rows, self.vocab_size), dtype=np.float32)
                rc = int(
                    self._lib.mate_cpu_forward_frontier_layers_m(
                        np_ptr(hidden),
                        np_ptr(cur_ids),
                        np_ptr(self._layer_descs),
                        np_ptr(self._layer_f32),
                        np_ptr(self._global_cfg),
                        np_ptr(self._global_f32),
                        np_ptr(chunk_logits),
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"mate_cpu_forward_frontier_layers_m failed with status {rc}")
                if not last_only or eff_last_only:
                    logits_chunks.append(chunk_logits)
                off += chunk
                continue

            # Exact pure-NumPy fallback path.
            eg_vecs = self._gather_engram_rows(cur_ids)
            if eg_vecs is not None:
                any_gated = any(layer.get("engram_gate_w") is not None for layer in self.layers)
                if not any_gated:
                    hidden = (hidden + eg_vecs * np.float32(self.engram_scale)).astype(np.float32)

            for l_idx, layer in enumerate(self.layers):
                if eg_vecs is not None and layer.get("engram_gate_w") is not None:
                    g = _np_sigmoid(hidden @ layer["engram_gate_w"])[:, None] * np.float32(self.engram_scale)
                    hidden = (hidden + eg_vecs * g).astype(np.float32)

                x_norm = _np_rmsnorm(hidden, layer["in_norm_w"], eps=self.rms_eps)
                m_kind = int(layer["mixer_kind"])
                if m_kind == FRONTIER_MIXER_GDN:
                    qkv = (x_norm @ layer["qkv_proj"].T).astype(np.float32)
                    z = (x_norm @ layer["z_proj"].T).astype(np.float32)
                    ab = (x_norm @ layer["ab_proj"].T).astype(np.float32)
                    nv = int(layer["num_v_heads"])
                    a_in = ab[:, :nv]
                    b_in = ab[:, nv:]
                    st = self._gdn_states[l_idx]
                    assert st is not None
                    gdn_out = _np_gdn_step_m(
                        qkv, z, a_in, b_in, layer["a_log"], layer["dt_bias"], layer["norm_w"], st,
                        num_k_heads=int(layer["num_k_heads"]),
                        num_v_heads=nv,
                        head_k_dim=int(layer["head_k_dim"]),
                        head_v_dim=int(layer["head_v_dim"]),
                        conv_state=self._gdn_conv_states[l_idx],
                        conv_w=layer.get("conv_w"),
                        conv_b=layer.get("conv_b"),
                        conv_apply_silu=bool(layer.get("conv_apply_silu", True)),
                        state_is_bf16=bool(layer.get("state_is_bf16", True)),
                        update_state=True,
                        norm_eps=self.rms_eps,
                    )
                    o_out = (gdn_out @ layer["o_proj"].T).astype(np.float32)
                else:
                    h_q = int(layer["h_q"])
                    h_kv = int(layer["h_kv"])
                    hd = int(layer["head_dim"])
                    q = (x_norm @ layer["q_proj"].T).reshape(chunk, h_q, hd)
                    k = (x_norm @ layer["k_proj"].T).reshape(chunk, h_kv, hd)
                    v = (x_norm @ layer["v_proj"].T).reshape(chunk, h_kv, hd)
                    if layer.get("q_norm_w") is not None:
                        q = _np_rmsnorm(q, layer["q_norm_w"], eps=self.rms_eps)
                    if layer.get("k_norm_w") is not None:
                        k = _np_rmsnorm(k, layer["k_norm_w"], eps=self.rms_eps)
                    cos_t = self._cos_tables[l_idx]
                    sin_t = self._sin_tables[l_idx]
                    assert cos_t is not None and sin_t is not None
                    q = _np_rope_apply_inplace(q, cos_t, sin_t, cur_pos, self.max_seq_len)
                    k = _np_rope_apply_inplace(k, cos_t, sin_t, cur_pos, self.max_seq_len)
                    kc = self._k_caches[l_idx]
                    vc = self._v_caches[l_idx]
                    assert kc is not None and vc is not None
                    for mt in range(chunk):
                        slot = (cur_pos + mt) % self.max_seq_len
                        kc[:, slot, :] = k[mt]
                        vc[:, slot, :] = v[mt]
                    attn_out = _np_qsa_sparse_attn_m(
                        q, kc, vc,
                        pos_start=cur_pos, max_seq=self.max_seq_len,
                        attn_scale=1.0 / math.sqrt(float(hd)),
                        page_size=int(layer.get("page_size", 4)),
                        top_k_blocks=int(layer.get("top_k_blocks", 512)),
                        n_sink_blocks=int(layer.get("n_sink_blocks", 4)),
                        n_local_blocks=int(layer.get("n_local_blocks", 32)),
                    )
                    o_out = (attn_out.reshape(chunk, h_q * hd) @ layer["o_proj"].T).astype(np.float32)

                hidden = (hidden + o_out).astype(np.float32)
                x_post = _np_rmsnorm(hidden, layer["post_norm_w"], eps=self.rms_eps)
                moe_out, _, _ = _np_moe_route_and_ffn_m(
                    x_post,
                    router_logits=None,
                    router_w=layer["router_w"],
                    router_bias=layer.get("router_bias"),
                    gate_up_ws=layer["experts_gu"],
                    down_ws=layer["experts_dn"],
                    top_k=int(layer["top_k"]),
                    routing_mode=int(layer.get("routing_mode", 0)),
                    renorm=bool(layer.get("renorm", True)),
                    route_scale=float(layer.get("route_scale", 1.0)),
                    act_kind=int(layer.get("act_kind", HRQ_ACT_SILU)),
                    gate_cap=float(layer.get("gate_cap", 4.0)),
                    up_cap=float(layer.get("up_cap", 25.0)),
                    shared_gu_w=layer.get("shared_gu"),
                    shared_down_w=layer.get("shared_dn"),
                    shared_gate_w=layer.get("shared_gate_w"),
                )
                hidden = (hidden + moe_out).astype(np.float32)

            normed = _np_rmsnorm(hidden, self.final_norm_w, eps=self.rms_eps)
            if eff_last_only:
                normed = normed[-1:]
            chunk_logits = (normed @ self.lm_head_w.T).astype(np.float32)
            if not last_only or eff_last_only:
                logits_chunks.append(chunk_logits)
            off += chunk

        self.seq_len = pos + m_total
        return np.ascontiguousarray(np.concatenate(logits_chunks, axis=0), dtype=np.float32)

    def prefill(self, input_ids: np.ndarray | Sequence[int] | torch.Tensor, last_only: bool = True) -> np.ndarray:
        self.reset()
        return self.forward_tokens(input_ids, pos=0, last_only=last_only)

    def decode_step(self, token_id: int, pos: int | None = None) -> np.ndarray:
        p = self.seq_len if pos is None else int(pos)
        if p < 0 or p + 1 > self.max_seq_len:
            raise ValueError(f"token range [{p}, {p + 1}) exceeds max_seq_len={self.max_seq_len}")
        if self.has_mojo_decode_step_fused:
            out_toks = np.empty((1,), dtype=np.int64)
            out_n = np.zeros((1,), dtype=np.int32)
            logits = np.empty((1, self.vocab_size), dtype=np.float32)
            rc = int(
                self._lib.mate_cpu_decode_step_fused(
                    np_ptr(self.embed_weight),
                    int(self.embed_weight.shape[0]),
                    int(token_id),
                    int(p),
                    1,
                    0,
                    0,
                    np_ptr(self._layer_descs),
                    np_ptr(self._layer_f32),
                    np_ptr(self._global_cfg),
                    np_ptr(self._global_f32),
                    np_ptr(out_toks),
                    np_ptr(out_n),
                    np_ptr(logits),
                )
            )
            if rc != 0:
                raise RuntimeError(f"mate_cpu_decode_step_fused failed with status {rc}")
            self.seq_len = p + int(out_n[0])
            return logits
        return self.forward_tokens(np.array([int(token_id)], dtype=np.int64), pos=p, last_only=False)

    def decode_greedy_steps(
        self,
        start_token_id: int,
        n_steps: int,
        pos: int | None = None,
        eos_token_id: int | Sequence[int] | None = None,
        return_last_logits: bool = False,
    ) -> list[int] | tuple[list[int], np.ndarray]:
        """Run n_steps autoregressive greedy decode steps inside one Mojo C-ABI call with fallback."""
        p = self.seq_len if pos is None else int(pos)
        steps = int(n_steps)
        if steps <= 0 or p >= self.max_seq_len:
            empty_l = np.empty((0, self.vocab_size), dtype=np.float32)
            return ([], empty_l) if return_last_logits else []
        eff_steps = min(steps, self.max_seq_len - p)

        if self.has_mojo_decode_step_fused:
            if eos_token_id is None:
                eos_arr = np.empty((0,), dtype=np.int64)
            elif isinstance(eos_token_id, (int, np.integer)):
                eos_arr = np.array([int(eos_token_id)], dtype=np.int64)
            else:
                eos_arr = np.asarray([int(x) for x in eos_token_id], dtype=np.int64)
            out_toks = np.empty((eff_steps,), dtype=np.int64)
            out_n = np.zeros((1,), dtype=np.int32)
            last_logits = np.empty((1, self.vocab_size), dtype=np.float32) if return_last_logits else None
            rc = int(
                self._lib.mate_cpu_decode_step_fused(
                    np_ptr(self.embed_weight),
                    int(self.embed_weight.shape[0]),
                    int(start_token_id),
                    int(p),
                    int(eff_steps),
                    np_ptr(eos_arr) if eos_arr.size > 0 else 0,
                    int(eos_arr.size),
                    np_ptr(self._layer_descs),
                    np_ptr(self._layer_f32),
                    np_ptr(self._global_cfg),
                    np_ptr(self._global_f32),
                    np_ptr(out_toks),
                    np_ptr(out_n),
                    np_ptr(last_logits) if last_logits is not None else 0,
                )
            )
            if rc != 0:
                raise RuntimeError(f"mate_cpu_decode_step_fused failed with status {rc}")
            emitted = int(out_n[0])
            self.seq_len = p + emitted
            toks = [int(t) for t in out_toks[:emitted].tolist()]
            if return_last_logits:
                assert last_logits is not None
                return toks, last_logits
            return toks

        # Automatic fallback when mate_cpu_decode_step_fused is unavailable.
        cur_tok = int(start_token_id)
        cur_pos = p
        out_list: list[int] = []
        last_l = np.empty((0, self.vocab_size), dtype=np.float32)
        for _ in range(eff_steps):
            step_logits = self.forward_tokens(np.array([cur_tok], dtype=np.int64), pos=cur_pos)
            cur_tok = int(np.argmax(step_logits[0]))
            cur_pos += 1
            out_list.append(cur_tok)
            last_l = step_logits
            if _is_eos(cur_tok, eos_token_id):
                break
        self.seq_len = cur_pos
        return (out_list, last_l) if return_last_logits else out_list

    def verify_tokens(self, token_ids: np.ndarray | Sequence[int] | torch.Tensor, pos: int | None = None) -> np.ndarray:
        p = self.seq_len if pos is None else int(pos)
        return self.forward_tokens(token_ids, pos=p, last_only=False)

    def generate(
        self,
        prompt_ids: np.ndarray | Sequence[int] | torch.Tensor,
        max_new_tokens: int = 32,
        use_suffix_spec: bool = True,
        max_draft: int = 3,
        eos_token_id: int | Sequence[int] | None = None,
    ) -> list[int]:
        """Greedy generation supporting M=1 fused Mojo decode and M=1+max_draft zero-GIL suffix verify."""
        if max_new_tokens <= 0:
            return []
        prompt_arr = (
            prompt_ids.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
            if isinstance(prompt_ids, torch.Tensor)
            else np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        )
        p_len = int(prompt_arr.shape[0])
        if p_len == 0:
            raise ValueError("prompt_ids must be non-empty")

        self.reset()
        logits = self.forward_tokens(prompt_arr, pos=0, last_only=True)
        cur_tok = int(np.argmax(logits[-1]))
        generated: list[int] = [cur_tok]
        if _is_eos(cur_tok, eos_token_id) or len(generated) >= max_new_tokens:
            return generated

        pos = p_len
        eff_spec = bool(use_suffix_spec and max_draft >= 1 and self.m_max >= 2)
        if not eff_spec and self.has_mojo_decode_step_fused:
            rem = min(max_new_tokens - len(generated), self.max_seq_len - pos)
            if rem > 0:
                rest = self.decode_greedy_steps(
                    cur_tok, rem, pos=pos, eos_token_id=eos_token_id, return_last_logits=False
                )
                assert isinstance(rest, list)
                generated.extend(rest)
            return generated

        history = np.empty((p_len + max_new_tokens + 8,), dtype=np.int32)
        history[:p_len] = prompt_arr.astype(np.int32)
        history[p_len] = np.int32(cur_tok)
        hist_len = p_len + 1
        draft_cap = min(int(max_draft), self.m_max - 1) if eff_spec else 0

        while len(generated) < max_new_tokens and pos < self.max_seq_len:
            rem_space = self.max_seq_len - pos
            rem_tokens = max_new_tokens - len(generated)
            if eff_spec and rem_space >= 2 and rem_tokens >= 2:
                k_cap = min(draft_cap, rem_space - 1, rem_tokens - 1)
                draft = _zero_gil_suffix_propose(history[:hist_len], max_draft=k_cap, min_match_len=1)
            else:
                draft = np.empty((0,), dtype=np.int32)

            if draft.size == 0:
                if self.has_mojo_decode_step_fused:
                    step_toks = self.decode_greedy_steps(
                        cur_tok, 1, pos=pos, eos_token_id=None, return_last_logits=False
                    )
                    assert isinstance(step_toks, list) and len(step_toks) == 1
                    cur_tok = step_toks[0]
                else:
                    step_logits = self.forward_tokens(np.array([cur_tok], dtype=np.int64), pos=pos)
                    cur_tok = int(np.argmax(step_logits[0]))
                pos += 1
                generated.append(cur_tok)
                history[hist_len] = np.int32(cur_tok)
                hist_len += 1
                if _is_eos(cur_tok, eos_token_id):
                    break
                continue

            snap_before = self.snapshot_state()
            m_batch = 1 + int(draft.size)
            batch_ids = np.empty((m_batch,), dtype=np.int64)
            batch_ids[0] = cur_tok
            batch_ids[1:] = draft.astype(np.int64)
            ver_logits = self.forward_tokens(batch_ids, pos=pos)

            accepted = 0
            hit_eos = False
            all_matched = True
            for k in range(int(draft.size)):
                pred = int(np.argmax(ver_logits[k]))
                if pred == int(draft[k]):
                    accepted += 1
                    generated.append(pred)
                    history[hist_len] = np.int32(pred)
                    hist_len += 1
                    if _is_eos(pred, eos_token_id) or len(generated) >= max_new_tokens:
                        hit_eos = True
                        all_matched = False
                        break
                else:
                    generated.append(pred)
                    history[hist_len] = np.int32(pred)
                    hist_len += 1
                    cur_tok = pred
                    all_matched = False
                    if _is_eos(pred, eos_token_id) or len(generated) >= max_new_tokens:
                        hit_eos = True
                    break

            if all_matched:
                bonus = int(np.argmax(ver_logits[m_batch - 1]))
                pos += m_batch
                self.seq_len = pos
                cur_tok = bonus
                generated.append(cur_tok)
                history[hist_len] = np.int32(cur_tok)
                hist_len += 1
                if _is_eos(cur_tok, eos_token_id):
                    break
            else:
                n_commit = accepted if hit_eos and len(generated) >= max_new_tokens else (accepted + 1)
                if n_commit < m_batch:
                    # Exact GDN + conv1d rollback to state after n_commit tokens.
                    self.restore_state(snap_before)
                    if n_commit > 0:
                        _ = self.forward_tokens(batch_ids[:n_commit], pos=pos, last_only=True)
                pos += n_commit
                self.seq_len = pos
                if hit_eos:
                    break

        return generated

    def memory_stats(self) -> dict[str, Any]:
        kv_bytes = int(sum((k.nbytes + v.nbytes) for k, v in zip(self._k_caches, self._v_caches) if k is not None and v is not None))
        gdn_bytes = int(sum(s.nbytes for s in self._gdn_states if s is not None))
        conv_bytes = int(sum(c.nbytes for c in self._gdn_conv_states if c is not None))
        return {
            "backend": "mojo_frontier_hybrid" if self.has_mojo_single_call else "numpy_hybrid_ref",
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
            "max_seq_len": self.max_seq_len,
            "kv_bytes": kv_bytes,
            "gdn_bytes": gdn_bytes,
            "conv_bytes": conv_bytes,
        }

