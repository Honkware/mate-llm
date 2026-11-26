"""Whole-model CPU fast decode runner backed by IH4-VNNI R8 GEMV and R4KV Mojo kernels."""
from __future__ import annotations

from collections.abc import Sequence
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
            self._lm_head_w_t = np.ascontiguousarray(w_f32.T)
            self._lm_head_bias = _as_f32_np(lm_head.bias) if lm_head.bias is not None else None
            self.vocab_size = int(lm_head.out_features)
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
            assert self._lm_head_w_t is not None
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
    ) -> list[int]:
        """Generate up to max_new_tokens using raw M=1 or suffix-speculative M=2..4 verify."""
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

        eff_spec = bool(use_suffix_spec and temperature <= 0.0 and max_draft >= 1 and self.m_max >= 2)
        draft_cap = min(int(max_draft), self.m_max - 1) if eff_spec else 0

        while len(generated) < max_new_tokens and pos < self.max_seq_len:
            rem_space = self.max_seq_len - pos
            rem_tokens = max_new_tokens - len(generated)
            if eff_spec and rem_space >= 2 and rem_tokens >= 2:
                k_cap = min(draft_cap, rem_space - 1, rem_tokens - 1)
                draft = cpu_suffix_speculate(
                    history[:hist_len], max_draft=k_cap, min_match_len=min_match_len
                )
            else:
                draft = np.empty((0,), dtype=np.int32)

            if draft.size == 0:
                step_logits = self.forward_tokens(np.array([cur_tok], dtype=np.int64), pos=pos)
                if temperature <= 0.0:
                    nxt = self._argmax_row(step_logits[0])
                else:
                    nxt = _sample_next_token(torch.from_numpy(step_logits[0]), temperature, top_p)
                pos += 1
                cur_tok = nxt
                generated.append(cur_tok)
                history[hist_len] = np.int32(cur_tok)
                hist_len += 1
                if _is_eos(cur_tok, eos_token_id):
                    break
                continue

            # Multi-token speculative verify pass: [cur_tok, d_0, ..., d_{K-1}] at [pos .. pos+K].
            m_batch = 1 + int(draft.size)
            batch_ids = np.empty((m_batch,), dtype=np.int64)
            batch_ids[0] = cur_tok
            batch_ids[1:] = draft.astype(np.int64)
            ver_logits = self.forward_tokens(batch_ids, pos=pos)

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
                if _is_eos(cur_tok, eos_token_id):
                    break

        return generated
