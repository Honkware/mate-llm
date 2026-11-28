#!/usr/bin/env python3
"""Standalone Frontier Showdown #2 quality evaluator (WikiText-2 PPL, KLD vs reference, top-1 agreement).

Evaluates quantized MATE variants against their native reference source over
configurable sliding/non-overlapping windows (default: 32 windows x 512 tokens):
- --target inkling: compares Inkling-2-Mini Native-NVFP4-MX8 (reference) against
  CPTC-13GB, CPTC-8.3GB, L4-13GB, L4-8.3GB.
- --target qwen38_27b: compares Qwen3.8-27B BF16 (reference) against
  CPTC-4b, CPTC-3b, CPTC-2b.
- --synthetic: builds compact deterministic models matching both architectures
  and runs full CPTC-TQIR quantization + PPL/KLD/top-1 evaluation on CPU in <3s.

Uses WikiText-2 test split via datasets/local cache when available and falls back
cleanly to a bundled deterministic long prose/code corpus with explicit
corpus_source metadata (never mislabels fallback text as WikiText-2).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mate.quantize import dequantize_matrix, quantize_matrix


INKLING_MODEL_NAME = "Inkling-2-Mini"
QWEN27B_MODEL_NAME = "Qwen3.8-27B"
DEFAULT_INKLING_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DEFAULT_QWEN27B_MODEL_ID = "Qwen/Qwen3.8-27B"

INKLING_REF_VARIANT = "Native-NVFP4-MX8"
INKLING_DEFAULT_VARIANTS = ("CPTC-13GB", "CPTC-8.3GB", "L4-13GB", "L4-8.3GB")

QWEN27B_REF_VARIANT = "BF16"
QWEN27B_DEFAULT_VARIANTS = ("CPTC-4b", "CPTC-3b", "CPTC-2b")

FALLBACK_CORPUS_SOURCE = "bundled_deterministic_prose_code_fallback"
WIKITEXT2_CORPUS_SOURCE = "wikitext-2-raw-v1:test"

_VARIANT_CANONICAL_MAP: dict[str, str] = {
    "native-nvfp4-mx8": "Native-NVFP4-MX8",
    "fp8dense": "FP8Dense",
    "cptc-13gb": "CPTC-13GB",
    "cptc-8.3gb": "CPTC-8.3GB",
    "l4-13gb": "L4-13GB",
    "l4-8.3gb": "L4-8.3GB",
    "bf16": "BF16",
    "cptc-4b": "CPTC-4b",
    "cptc-3b": "CPTC-3b",
    "cptc-2b": "CPTC-2b",
}


# Bundled deterministic long prose and code fallback corpus (strictly plain ASCII).
_BUNDLED_FALLBACK_SEGMENTS: tuple[str, ...] = (
    (
        "Modern autoregressive language model serving separates into two distinct hardware "
        "regimes. Prefill processes long prompt sequences in parallel, saturating matrix "
        "multiply units where arithmetic intensity exceeds several hundred operations per "
        "byte transferred from device memory. Decode generates one token per stream at a "
        "time, shifting the bottleneck directly onto global memory bandwidth. Reducing "
        "weight precision from sixteen bits per parameter down to two, three, or four bits "
        "shrinks the byte traffic per token proportionally, provided dequantization stays "
        "fused in registers and shared memory without writing expanded tiles back to DRAM.\n\n"
    ),
    (
        "In a rotated trellis quantizer, orthogonal preprocessing via a fast Walsh-Hadamard "
        "transform spreads extreme channel outliers uniformly across every group of coordinates. "
        "Because the transform is norm-preserving and invertible in O(N log N) additions and "
        "subtractions, the quantizer faces an approximately isotropic Gaussian distribution "
        "whose quantization error behaves predictably across layers. Dynamic programming over "
        "the trellis state graph selects code paths that minimize squared reconstruction error "
        "for each row block, achieving lower Kullback-Leibler divergence than scalar round-to-nearest "
        "quantization at identical bit budgets.\n\n"
    ),
    (
        "Sparse mixture-of-experts architectures decouple total parameter capacity from per-token "
        "compute by activating only a small subset of routed feed-forward experts per layer. "
        "When the full expert pool exceeds single-GPU memory, a three-tier placement policy keeps "
        "the hottest experts pinned in GPU memory, maintains an exclusive victim cache in pinned "
        "host RAM, and streams rare cold experts from aligned NVMe storage. Strict exclusivity "
        "across tiers avoids redundant copies, while deterministic parallel sum reduction guarantees "
        "bit-exact numerical parity between offloaded execution and a fully resident reference.\n\n"
    ),
    (
        "Long-context serving introduces a secondary memory pressure from key and value caches. "
        "Contiguous sixteen-bit caches grow linearly with both batch size and sequence length, "
        "forcing abrupt context cliffs at high concurrency. Paged four-bit rotated KV caches "
        "compress each page block with orthogonal transforms and blockwise scales, cutting cache "
        "footprint by roughly four times and leaving hot-expert VRAM allocations intact even as "
        "conversation depth reaches four thousand tokens and beyond.\n\n"
    ),
    (
        "def atomic_write_json(path, payload):\n"
        "    import json, os\n"
        "    tmp_path = str(path) + '.tmp.' + str(os.getpid())\n"
        "    encoded = json.dumps(payload, indent=2, sort_keys=False) + '\\n'\n"
        "    with open(tmp_path, 'w', encoding='ascii') as fh:\n"
        "        fh.write(encoded)\n"
        "        fh.flush()\n"
        "        os.fsync(fh.fileno())\n"
        "    os.replace(tmp_path, path)\n\n"
    ),
    (
        "def exact_rejection_accept_prob(p_target, q_draft):\n"
        "    if q_draft <= 0.0:\n"
        "        return 1.0 if p_target > 0.0 else 0.0\n"
        "    ratio = p_target / q_draft\n"
        "    return 1.0 if ratio >= 1.0 else ratio\n\n"
    ),
    (
        "Hybrid recurrent and attention backbones interleave linear-time gated delta recurrence "
        "layers with periodic full-attention layers. The recurrent layers maintain constant-size "
        "state per sequence regardless of prompt depth, while the full-attention layers provide "
        "exact content-addressable retrieval across distant spans. Speculative verification over "
        "such hybrids requires checkpointing and rolling back both recurrent state matrices and "
        "causal convolution rings whenever a draft suffix diverges from the exact target model.\n\n"
    ),
    (
        "Looped transformer architectures reuse a core block of layers across multiple iterative "
        "passes, augmented with low-rank pass-conditioned residual controllers. Because the core "
        "weights stay resident in L2 cache across iterations while the controllers remain small "
        "enough to hold in full precision, sensitivity-aware mixed-bit quantization preserves "
        "perplexity and top-one token agreement far better than uniform aggressive compression.\n\n"
    ),
    (
        "class PagedRingBuffer:\n"
        "    def __init__(self, capacity):\n"
        "        self.capacity = int(capacity)\n"
        "        self.data = [0.0] * self.capacity\n"
        "        self.head = 0\n"
        "        self.size = 0\n"
        "    def push(self, value):\n"
        "        idx = (self.head + self.size) % self.capacity\n"
        "        self.data[idx] = float(value)\n"
        "        if self.size < self.capacity:\n"
        "            self.size += 1\n"
        "        else:\n"
        "            self.head = (self.head + 1) % self.capacity\n\n"
    ),
    (
        "Evaluating quantization quality requires measuring both corpus perplexity and direct "
        "distributional fidelity against the native unquantized or source-precision checkpoint. "
        "Perplexity captures aggregate next-token negative log-likelihood on held-out text, while "
        "forward Kullback-Leibler divergence KL(P_ref || P_quant) and top-one argmax agreement "
        "directly quantify how closely the compressed logits track the reference distribution "
        "token by token across every evaluation window.\n\n"
    ),
)


def _atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    encoded = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    with open(tmp_path, "w", encoding="ascii") as fh:
        fh.write(encoded)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)


def detect_hw_tier(requested: str | None = None) -> str:
    if requested:
        return str(requested)
    if not torch.cuda.is_available():
        return "cpu_ddr5"
    name = torch.cuda.get_device_name(0).lower()
    if "5090" in name:
        return "runpod_5090"
    if "pro 6000" in name or "b200" in name or "rtx pro" in name:
        return "colab_g4_pro6000"
    if "l4" in name:
        return "colab_l4"
    return "colab_l4"


def resolve_device(requested: str = "auto") -> torch.device:
    req = str(requested).strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_variant_name(name: str) -> str:
    key = name.strip().lower()
    return _VARIANT_CANONICAL_MAP.get(key, name.strip())


def parse_variants_arg(raw: str | None, default_variants: tuple[str, ...]) -> tuple[str, ...]:
    if not raw:
        return default_variants
    out: list[str] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        canon = normalize_variant_name(tok)
        if canon not in out:
            out.append(canon)
    if not out:
        raise ValueError("--variants must contain at least one variant name")
    return tuple(out)


def _build_bundled_fallback_text(min_chars: int = 120000) -> str:
    """Build deterministic plain-ASCII prose/code corpus with varied section markers."""
    chunks: list[str] = []
    total = 0
    block_idx = 0
    n_seg = len(_BUNDLED_FALLBACK_SEGMENTS)
    while total < min_chars:
        seg = _BUNDLED_FALLBACK_SEGMENTS[block_idx % n_seg]
        header = f"=== Document {block_idx:03d} | Topic {(block_idx * 7 + 3) % 97:02d} ===\n"
        piece = header + seg
        chunks.append(piece)
        total += len(piece)
        block_idx += 1
    return "".join(chunks)


def load_eval_corpus(
    *,
    corpus_file: str | Path | None = None,
    offline: bool = False,
    synthetic: bool = False,
    min_chars: int = 120000,
) -> tuple[str, str]:
    """Load WikiText-2 test split if available, else fall back honestly to bundled text.

    Returns (text, corpus_source). Never labels fallback text as WikiText-2.
    """
    if corpus_file is not None:
        p = Path(corpus_file)
        if not p.is_file():
            raise FileNotFoundError(f"corpus file not found: {p}")
        text = p.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            raise ValueError(f"corpus file is empty: {p}")
        return text, f"local_file:{p.name}"

    try:
        from datasets import DownloadConfig, load_dataset
    except Exception:
        load_dataset = None
        DownloadConfig = None

    if load_dataset is not None and DownloadConfig is not None:
        for local_only in (True,) if (offline or synthetic) else (True, False):
            try:
                ds = load_dataset(
                    "wikitext",
                    "wikitext-2-raw-v1",
                    split="test",
                    download_config=DownloadConfig(local_files_only=local_only),
                )
                lines = [str(row.get("text", "")) for row in ds]
                joined = "\n".join(line for line in lines if line)
                if len(joined.strip()) >= 1024:
                    return joined, WIKITEXT2_CORPUS_SOURCE
            except Exception:
                continue

    return _build_bundled_fallback_text(min_chars=min_chars), FALLBACK_CORPUS_SOURCE


def encode_corpus_tokens(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
    else:
        out = tokenizer(text, return_tensors="pt")
        ids = out["input_ids"][0].tolist()
    return [int(t) for t in ids]


def build_eval_windows(
    token_ids: Sequence[int],
    *,
    num_windows: int = 32,
    window_len: int = 512,
    stride: int | None = None,
) -> tuple[list[torch.Tensor], bool]:
    """Slice token stream into num_windows tensors of shape [1, window_len].

    Returns (windows, corpus_wrapped).
    """
    if num_windows <= 0:
        raise ValueError(f"num_windows must be positive, got {num_windows}")
    if window_len < 2:
        raise ValueError(f"window_len must be >= 2, got {window_len}")
    step = window_len if stride is None else int(stride)
    if step <= 0:
        raise ValueError(f"stride must be positive, got {step}")

    ids = [int(t) for t in token_ids]
    if len(ids) < 2:
        raise ValueError("token_ids must contain at least 2 tokens")

    needed = (num_windows - 1) * step + window_len
    wrapped = False
    if len(ids) < needed:
        wrapped = True
        reps = (needed + len(ids) - 1) // len(ids)
        ids = (ids * reps)[:needed]

    windows: list[torch.Tensor] = []
    for w_idx in range(num_windows):
        start = w_idx * step
        chunk = ids[start : start + window_len]
        windows.append(torch.tensor([chunk], dtype=torch.long))
    return windows, wrapped


class _AsciiQualityTokenizer:
    """Deterministic ASCII tokenizer for synthetic quality tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id: int | None = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return [2]
        mod = max(4, self.vocab_size - 3)
        return [2 + (ord(ch) % mod) for ch in text]


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class _CausalGQAAttention(nn.Module):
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
        self.q_proj: nn.Module = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj: nn.Module = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj: nn.Module = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj: nn.Module = nn.Linear(num_heads * head_dim, hidden, bias=False)
        with torch.no_grad():
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                proj.weight.normal_(0.0, 0.08, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _SyntheticSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj: nn.Module = nn.Linear(hidden, inter, bias=False)
        self.up_proj: nn.Module = nn.Linear(hidden, inter, bias=False)
        self.down_proj: nn.Module = nn.Linear(inter, hidden, bias=False)
        with torch.no_grad():
            for proj in (self.gate_proj, self.up_proj, self.down_proj):
                proj.weight.normal_(0.0, 0.08, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SyntheticMoEFFN(nn.Module):
    def __init__(
        self,
        hidden: int,
        expert_dim: int,
        num_experts: int,
        top_k: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [_SyntheticSwiGLU(hidden, expert_dim, gen) for _ in range(num_experts)]
        )
        self.shared_expert = _SyntheticSwiGLU(hidden, expert_dim, gen)
        with torch.no_grad():
            self.router.weight.normal_(0.0, 0.15, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        logits = self.router(x_flat)
        top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)
        weights = F.softmax(top_vals.float(), dim=-1).to(x.dtype)

        acc = self.shared_expert(x_flat)
        for eid, exp in enumerate(self.experts):
            mask = top_idx == eid
            if not bool(mask.any()):
                continue
            tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
            exp_out = exp(x_flat[tok_ids])
            w = weights[tok_ids, slot_ids].unsqueeze(-1)
            acc.index_add_(0, tok_ids, exp_out * w)
        return acc.view(orig_shape)


class _SyntheticInklingLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        expert_dim: int,
        num_experts: int,
        top_k: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(hidden)
        self.self_attn = _CausalGQAAttention(hidden, num_heads, num_kv_heads, head_dim, gen)
        self.post_attention_layernorm = _RMSNorm(hidden)
        self.mlp = _SyntheticMoEFFN(hidden, expert_dim, num_experts, top_k, gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _SyntheticInklingQualityModel(nn.Module):
    """Compact Inkling-2-Mini architecture: looped core layer + exit layer + sparse MoE."""

    def __init__(self, vocab_size: int = 64, hidden: int = 32, seed: int = 42) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="inkling2_loop",
            vocab_size=vocab_size,
            hidden_size=hidden,
            num_hidden_layers=2,
            num_passes=2,
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        # Layer 0 models the looped core (L0-19 in full model); Layer 1 models exit (L20-23).
        self.layers = nn.ModuleList(
            [
                _SyntheticInklingLayer(
                    hidden=hidden,
                    num_heads=4,
                    num_kv_heads=2,
                    head_dim=hidden // 4,
                    expert_dim=hidden,
                    num_experts=2,
                    top_k=1,
                    gen=gen,
                )
                for _ in range(2)
            ]
        )
        self.loop_gate = nn.Parameter(torch.tensor([0.65, 0.35], dtype=torch.float32))
        self.norm = _RMSNorm(hidden)
        self.lm_head: nn.Module = nn.Linear(hidden, vocab_size, bias=False)
        with torch.no_grad():
            self.embed_tokens.weight.normal_(0.0, 0.25, generator=gen)
            self.lm_head.weight.normal_(0.0, 0.25, generator=gen)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        # Execute core layer across 2 looped passes with pass-gated residual blending.
        h_pass0 = self.layers[0](h)
        h_pass1 = self.layers[0](h_pass0)
        g = torch.softmax(self.loop_gate.to(h.dtype), dim=0)
        h = g[0] * h_pass0 + g[1] * h_pass1
        # Exit layer.
        h = self.layers[1](h)
        return self.lm_head(self.norm(h))


class _SyntheticGDNMixer(nn.Module):
    """Fast causal depthwise-conv + gated linear mixer modeling Qwen3.8-27B GDN layers."""

    def __init__(self, hidden: int, gen: torch.Generator) -> None:
        super().__init__()
        self.in_proj: nn.Module = nn.Linear(hidden, hidden * 2, bias=False)
        self.conv1d = nn.Conv1d(hidden, hidden, kernel_size=4, groups=hidden, bias=True)
        self.out_proj: nn.Module = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.in_proj.weight.normal_(0.0, 0.08, generator=gen)
            self.conv1d.weight.normal_(0.0, 0.1, generator=gen)
            assert self.conv1d.bias is not None
            self.conv1d.bias.zero_()
            self.out_proj.weight.normal_(0.0, 0.08, generator=gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        uv = self.in_proj(x)
        u, v = uv.chunk(2, dim=-1)
        u_t = u.transpose(1, 2)
        u_pad = F.pad(u_t, (3, 0))
        conv_out = self.conv1d(u_pad).transpose(1, 2)
        return self.out_proj(F.silu(conv_out) * torch.sigmoid(v))


class _SyntheticQwen27BLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, *, use_gdn: bool, gen: torch.Generator) -> None:
        super().__init__()
        self.layer_type = "linear_attention" if use_gdn else "full_attention"
        self.input_layernorm = _RMSNorm(hidden)
        if use_gdn:
            self.mixer: nn.Module = _SyntheticGDNMixer(hidden, gen)
        else:
            self.mixer = _CausalGQAAttention(
                hidden, num_heads=4, num_kv_heads=2, head_dim=hidden // 4, gen=gen
            )
        self.post_attention_layernorm = _RMSNorm(hidden)
        self.mlp = _SyntheticSwiGLU(hidden, inter, gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _SyntheticQwen27BQualityModel(nn.Module):
    """Compact Qwen3.8-27B hybrid GDN + Full-Attention dense model for fast CPU verification."""

    def __init__(self, vocab_size: int = 64, hidden: int = 32, seed: int = 73) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="qwen3_8_27b",
            vocab_size=vocab_size,
            hidden_size=hidden,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [
                _SyntheticQwen27BLayer(hidden, hidden * 2, use_gdn=True, gen=gen),
                _SyntheticQwen27BLayer(hidden, hidden * 2, use_gdn=False, gen=gen),
            ]
        )
        self.norm = _RMSNorm(hidden)
        self.lm_head: nn.Module = nn.Linear(hidden, vocab_size, bias=False)
        with torch.no_grad():
            self.embed_tokens.weight.normal_(0.0, 0.25, generator=gen)
            self.lm_head.weight.normal_(0.0, 0.25, generator=gen)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.norm(h))


class _SyntheticQuantizedLinear(nn.Module):
    """Real CPTC-TQIR quantize_matrix + dequantize_matrix wrapper with cached BLAS forward on CPU."""

    def __init__(
        self,
        linear: nn.Linear,
        *,
        bits: int,
        trellis_depth: int,
        seed: int,
        role: str,
    ) -> None:
        super().__init__()
        self.bits = int(bits)
        self.role = str(role)
        qm = quantize_matrix(
            linear.weight.detach(),
            bits=int(bits),
            trellis_depth=int(trellis_depth),
            mode="mse",
            seed=int(seed),
            role=role,
        )
        self.quantized = qm
        w_deq = dequantize_matrix(qm).to(dtype=linear.weight.dtype)
        self.register_buffer("w_deq", w_deq)
        if linear.bias is not None:
            self.register_buffer("bias_buf", linear.bias.detach().clone())
        else:
            self.bias_buf: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.w_deq.to(device=x.device, dtype=x.dtype), self.bias_buf)


def _set_submodule(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent: nn.Module = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _quantize_synthetic_inkling(
    ref_model: _SyntheticInklingQualityModel,
    variant: str,
    *,
    trellis_depth: int = 6,
    seed: int = 101,
) -> nn.Module:
    """Clone reference synthetic Inkling-2-Mini and quantize via real MATE CPTC-TQIR."""
    canon = normalize_variant_name(variant)
    if canon == INKLING_REF_VARIANT:
        return copy.deepcopy(ref_model).eval()

    if canon in ("CPTC-13GB", "L4-13GB"):
        early_routed_bits, exit_routed_bits, dense_bits, head_bits = 3, 4, 4, 4
    elif canon in ("CPTC-8.3GB", "L4-8.3GB"):
        early_routed_bits, exit_routed_bits, dense_bits, head_bits = 2, 3, 3, 4
    else:
        raise ValueError(
            f"unsupported Inkling variant {variant!r}; expected one of "
            f"{(INKLING_REF_VARIANT, *INKLING_DEFAULT_VARIANTS)}"
        )

    q_model = copy.deepcopy(ref_model).eval()
    # Keep router in full precision (controller invariant); quantize attn, experts, and head.
    idx = 0
    for name, mod in list(q_model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if name.endswith(".router") or name == "router":
            continue
        if name == "lm_head":
            bits = head_bits
            role = "lm_head"
        elif ".experts." in name:
            is_exit = name.startswith("layers.1.")
            bits = exit_routed_bits if is_exit else early_routed_bits
            role = "routed_expert"
        elif ".shared_expert." in name:
            bits = 4
            role = "shared_expert"
        else:
            bits = dense_bits
            role = "dense"
        q_lin = _SyntheticQuantizedLinear(
            mod,
            bits=bits,
            trellis_depth=trellis_depth,
            seed=seed + idx,
            role=role,
        )
        _set_submodule(q_model, name, q_lin)
        idx += 1
    return q_model.eval()


def _quantize_synthetic_qwen27b(
    ref_model: _SyntheticQwen27BQualityModel,
    variant: str,
    *,
    trellis_depth: int = 6,
    seed: int = 202,
) -> nn.Module:
    """Clone reference synthetic Qwen3.8-27B and quantize via real MATE CPTC-TQIR."""
    canon = normalize_variant_name(variant)
    if canon == QWEN27B_REF_VARIANT:
        return copy.deepcopy(ref_model).eval()

    bit_map = {"CPTC-4b": 4, "CPTC-3b": 3, "CPTC-2b": 2}
    if canon not in bit_map:
        raise ValueError(
            f"unsupported Qwen3.8-27B variant {variant!r}; expected one of "
            f"{(QWEN27B_REF_VARIANT, *QWEN27B_DEFAULT_VARIANTS)}"
        )
    bits = bit_map[canon]
    head_bits = max(bits, 4)

    q_model = copy.deepcopy(ref_model).eval()
    idx = 0
    for name, mod in list(q_model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        b_use = head_bits if name == "lm_head" else bits
        role = "lm_head" if name == "lm_head" else "dense"
        q_lin = _SyntheticQuantizedLinear(
            mod,
            bits=b_use,
            trellis_depth=trellis_depth,
            seed=seed + idx,
            role=role,
        )
        _set_submodule(q_model, name, q_lin)
        idx += 1
    return q_model.eval()


def _extract_logits_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"unsupported model forward output type: {type(out)!r}")


def _forward_full_sequence_logits(
    model_or_fn: Any,
    input_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    ids = input_ids.to(device=device, dtype=torch.long)
    with torch.no_grad():
        out = model_or_fn(ids)
    logits = _extract_logits_tensor(out)
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    return logits


def _make_hybrid_runner_logits_fn(
    model: nn.Module,
    tokenizer: Any,
    *,
    window_len: int,
    kv_mode: str,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Run HybridFastDecodeRunner.prefill(..., capture_hidden=True) + lm_head for all positions."""
    from mate.hybrid_decode import HybridFastDecodeRunner

    runner = HybridFastDecodeRunner(
        model,
        tokenizer=tokenizer,
        max_seq_len=max(window_len + 64, 512),
        kv_mode=kv_mode,
        use_cuda_graph=False,
    )

    def _fn(input_ids: torch.Tensor) -> torch.Tensor:
        bsz = int(input_ids.shape[0])
        outs: list[torch.Tensor] = []
        for bi in range(bsz):
            seq = input_ids[bi : bi + 1]
            runner.prefill(seq, chunk_size=int(seq.shape[1]), capture_hidden=True)
            h = runner._last_hidden_tap
            if h is None:
                raise RuntimeError("HybridFastDecodeRunner.prefill did not populate _last_hidden_tap")
            logits = runner._lm_head(h)
            cap = getattr(runner, "_final_logit_softcapping", None)
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            outs.append(logits)
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

    return _fn


@dataclass
class QualityEvalResult:
    model: str
    variant: str
    ref_variant: str
    hw_tier: str
    wikitext2_ppl: float
    ref_ppl: float
    delta_ppl: float
    kld_vs_ref: float
    top1_agreement: float
    windows_evaluated: int
    tokens_evaluated: int
    window_len: int
    corpus_source: str
    corpus_wrapped: bool
    synthetic: bool
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_window_metrics_from_logits(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> dict[str, float]:
    """Compute next-token NLL sums, forward KL(P_ref || P_cand) sum, and top-1 match count."""
    if ref_logits.ndim == 2:
        ref_logits = ref_logits.unsqueeze(0)
    if cand_logits.ndim == 2:
        cand_logits = cand_logits.unsqueeze(0)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)

    ref_shift = ref_logits[:, :-1, :].to(dtype=torch.float32)
    cand_shift = cand_logits[:, :-1, :].to(dtype=torch.float32)
    targets = input_ids[:, 1:].to(device=ref_shift.device, dtype=torch.long)

    bsz, n_pos, vocab = ref_shift.shape
    n_tokens = int(bsz * n_pos)
    if n_tokens <= 0:
        raise ValueError("input_ids must have sequence length >= 2")

    log_p = F.log_softmax(ref_shift, dim=-1)
    log_q = F.log_softmax(cand_shift, dim=-1)
    p = log_p.exp()

    ref_nll_sum = float(
        F.nll_loss(log_p.reshape(-1, vocab), targets.reshape(-1), reduction="sum").item()
    )
    cand_nll_sum = float(
        F.nll_loss(log_q.reshape(-1, vocab), targets.reshape(-1), reduction="sum").item()
    )
    kl_per_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    kld_sum = float(kl_per_tok.sum(dtype=torch.float64).item())

    ref_top1 = ref_shift.argmax(dim=-1)
    cand_top1 = cand_shift.argmax(dim=-1)
    top1_matches = int((ref_top1 == cand_top1).sum().item())

    return {
        "ref_nll_sum": ref_nll_sum,
        "cand_nll_sum": cand_nll_sum,
        "kld_sum": kld_sum,
        "top1_matches": float(top1_matches),
        "tokens": float(n_tokens),
    }


class _ReferenceLogitsCache:
    """Stores reference shift-logits in RAM (small/synthetic) or temp disk files (large live models)."""

    def __init__(self, *, max_ram_bytes: int = 256 * 1024 * 1024) -> None:
        self.max_ram_bytes = int(max_ram_bytes)
        self._ram_entries: dict[int, torch.Tensor] = {}
        self._ram_bytes = 0
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._disk_paths: dict[int, Path] = {}
        self.ref_nll_sum: float = 0.0
        self.tokens_evaluated: int = 0
        self.windows_evaluated: int = 0

    def put(self, batch_idx: int, logits_shift: torch.Tensor) -> None:
        t_cpu = logits_shift.detach().to(device="cpu")
        est_bytes = int(t_cpu.numel()) * (2 if t_cpu.dtype in (torch.float16, torch.bfloat16) else 4)
        if self._ram_bytes + est_bytes <= self.max_ram_bytes:
            self._ram_entries[batch_idx] = t_cpu
            self._ram_bytes += est_bytes
            return
        if self._tmp_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="mate_quality_ref_")
        p = Path(self._tmp_dir.name) / f"ref_batch_{batch_idx:04d}.pt"
        torch.save(t_cpu.to(dtype=torch.float16), p)
        self._disk_paths[batch_idx] = p

    def get(self, batch_idx: int, device: torch.device) -> torch.Tensor:
        if batch_idx in self._ram_entries:
            return self._ram_entries[batch_idx].to(device=device, dtype=torch.float32)
        p = self._disk_paths[batch_idx]
        t = torch.load(p, map_location="cpu", weights_only=True)
        return t.to(device=device, dtype=torch.float32)

    def close(self) -> None:
        self._ram_entries.clear()
        self._disk_paths.clear()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None


def _collect_reference_cache(
    ref_forward: Any,
    windows: Sequence[torch.Tensor],
    *,
    device: torch.device,
    batch_size: int = 1,
) -> _ReferenceLogitsCache:
    cache = _ReferenceLogitsCache()
    n_win = len(windows)
    b_idx = 0
    for s0 in range(0, n_win, batch_size):
        batch = torch.cat(list(windows[s0 : s0 + batch_size]), dim=0)
        logits = _forward_full_sequence_logits(ref_forward, batch, device)
        ref_shift = logits[:, :-1, :].to(dtype=torch.float32)
        targets = batch[:, 1:].to(device=ref_shift.device, dtype=torch.long)
        vocab = int(ref_shift.shape[-1])
        log_p = F.log_softmax(ref_shift, dim=-1)
        nll = float(
            F.nll_loss(log_p.reshape(-1, vocab), targets.reshape(-1), reduction="sum").item()
        )
        cache.ref_nll_sum += nll
        cache.tokens_evaluated += int(targets.numel())
        cache.windows_evaluated += int(batch.shape[0])
        cache.put(b_idx, ref_shift)
        b_idx += 1
        del logits, ref_shift, log_p
    return cache


def _evaluate_candidate_against_cache(
    cand_forward: Any,
    windows: Sequence[torch.Tensor],
    ref_cache: _ReferenceLogitsCache,
    *,
    model_name: str,
    variant: str,
    ref_variant: str,
    hw_tier: str,
    corpus_source: str,
    corpus_wrapped: bool,
    synthetic: bool,
    device: torch.device,
    batch_size: int = 1,
) -> QualityEvalResult:
    t0 = time.perf_counter()
    cand_nll_sum = 0.0
    kld_sum = 0.0
    top1_matches = 0
    tokens_total = 0

    b_idx = 0
    for s0 in range(0, len(windows), batch_size):
        batch = torch.cat(list(windows[s0 : s0 + batch_size]), dim=0)
        cand_logits = _forward_full_sequence_logits(cand_forward, batch, device)
        cand_shift = cand_logits[:, :-1, :].to(dtype=torch.float32)
        ref_shift = ref_cache.get(b_idx, device=cand_shift.device)
        targets = batch[:, 1:].to(device=cand_shift.device, dtype=torch.long)
        vocab = int(cand_shift.shape[-1])

        log_p = F.log_softmax(ref_shift, dim=-1)
        log_q = F.log_softmax(cand_shift, dim=-1)
        p = log_p.exp()

        cand_nll_sum += float(
            F.nll_loss(log_q.reshape(-1, vocab), targets.reshape(-1), reduction="sum").item()
        )
        kld_sum += float((p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0).sum(dtype=torch.float64).item())
        top1_matches += int((ref_shift.argmax(dim=-1) == cand_shift.argmax(dim=-1)).sum().item())
        tokens_total += int(targets.numel())
        b_idx += 1
        del cand_logits, cand_shift, ref_shift, log_p, log_q, p

    denom = max(1, tokens_total)
    ref_ppl = math.exp(min(ref_cache.ref_nll_sum / float(max(1, ref_cache.tokens_evaluated)), 80.0))
    cand_ppl = math.exp(min(cand_nll_sum / float(denom), 80.0))
    delta_ppl = cand_ppl - ref_ppl
    kld_vs_ref = kld_sum / float(denom)
    top1_agreement = float(top1_matches) / float(denom)
    elapsed_s = time.perf_counter() - t0

    return QualityEvalResult(
        model=model_name,
        variant=variant,
        ref_variant=ref_variant,
        hw_tier=hw_tier,
        wikitext2_ppl=round(cand_ppl, 6),
        ref_ppl=round(ref_ppl, 6),
        delta_ppl=round(delta_ppl, 6),
        kld_vs_ref=round(kld_vs_ref, 6),
        top1_agreement=round(top1_agreement, 6),
        windows_evaluated=int(len(windows)),
        tokens_evaluated=int(tokens_total),
        window_len=int(windows[0].shape[1]) if windows else 0,
        corpus_source=corpus_source,
        corpus_wrapped=bool(corpus_wrapped),
        synthetic=bool(synthetic),
        elapsed_s=round(elapsed_s, 4),
    )


def _clear_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _evaluate_inkling_target(
    *,
    variants: Sequence[str],
    model_id: str,
    num_windows: int,
    window_len: int,
    stride: int | None,
    corpus_text: str,
    corpus_source: str,
    hw_tier: str,
    device: torch.device,
    synthetic: bool,
    seed: int,
) -> list[QualityEvalResult]:
    if synthetic:
        tok = _AsciiQualityTokenizer(vocab_size=64)
        token_ids = encode_corpus_tokens(tok, corpus_text)
        windows, wrapped = build_eval_windows(
            token_ids, num_windows=num_windows, window_len=window_len, stride=stride
        )
        ref_model = _SyntheticInklingQualityModel(vocab_size=64, hidden=32, seed=seed).to(device).eval()
        batch_sz = min(32, len(windows))
        ref_cache = _collect_reference_cache(ref_model, windows, device=device, batch_size=batch_sz)
        results: list[QualityEvalResult] = []
        try:
            for v_idx, variant in enumerate(variants):
                canon = normalize_variant_name(variant)
                cand_model = _quantize_synthetic_inkling(
                    ref_model, canon, trellis_depth=6, seed=seed + 100 * (v_idx + 1)
                ).to(device).eval()
                res = _evaluate_candidate_against_cache(
                    cand_model,
                    windows,
                    ref_cache,
                    model_name=INKLING_MODEL_NAME,
                    variant=canon,
                    ref_variant=INKLING_REF_VARIANT,
                    hw_tier=hw_tier,
                    corpus_source=corpus_source,
                    corpus_wrapped=wrapped,
                    synthetic=True,
                    device=device,
                    batch_size=batch_sz,
                )
                results.append(res)
                del cand_model
        finally:
            ref_cache.close()
        return results

    # Live Inkling-2-Mini evaluation via exact Inkling2LoopForCausalLM loader and fused CUDA runner.
    from benchmarks.bench_inkling2_mini import VARIANT_SPECS, load_inkling2_exact_from_safetensors
    from mate.inkling2_exact import Inkling2FusedRunner
    from mate.stream_quant import QUANT_PROFILES

    def _make_exact_inkling_logits_fn(exact_model: nn.Module, *, dense_fp8: bool = False) -> Any:
        runner = Inkling2FusedRunner(
            exact_model,
            max_seq_len=int(window_len) + 32,
            max_batch_size=1,
            global_kv_mode="bf16",
            sliding_kv_mode="bf16",
            sliding_ring_pad=min(128, max(64, int(window_len) // 4)),
            use_cuda_graph=False,
            dense_fp8=dense_fp8,
            device=device,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )

        @torch.inference_mode()
        def _fn(batch_ids: torch.Tensor) -> torch.Tensor:
            outs = []
            for row_i in range(int(batch_ids.shape[0])):
                row = batch_ids[row_i : row_i + 1].to(device=device, dtype=torch.long)
                lg = runner.prefill(row, chunk_size=min(128, int(window_len)), return_all_logits=True)
                outs.append(lg.float())
            return torch.cat(outs, dim=0)

        return _fn

    ref_spec = VARIANT_SPECS[INKLING_REF_VARIANT]
    ref_prof = QUANT_PROFILES[ref_spec.quant_profile]
    ref_model, tok, _ = load_inkling2_exact_from_safetensors(
        model_id=model_id,
        variant=ref_spec,
        prof=ref_prof,
        device=device,
        seed=seed,
    )
    token_ids = encode_corpus_tokens(tok, corpus_text)
    windows, wrapped = build_eval_windows(
        token_ids, num_windows=num_windows, window_len=window_len, stride=stride
    )
    ref_fn = _make_exact_inkling_logits_fn(ref_model, dense_fp8=False)
    ref_cache = _collect_reference_cache(ref_fn, windows, device=device, batch_size=1)
    del ref_fn
    _clear_mem(device)

    results = []
    norm_variants = [normalize_variant_name(v) for v in variants]
    try:
        if "FP8Dense" in norm_variants:
            fp8_fn = _make_exact_inkling_logits_fn(ref_model, dense_fp8=True)
            results.append(
                _evaluate_candidate_against_cache(
                    fp8_fn,
                    windows,
                    ref_cache,
                    model_name=INKLING_MODEL_NAME,
                    variant="FP8Dense",
                    ref_variant=INKLING_REF_VARIANT,
                    hw_tier=hw_tier,
                    corpus_source=corpus_source,
                    corpus_wrapped=wrapped,
                    synthetic=False,
                    device=device,
                    batch_size=1,
                )
            )
            del fp8_fn
        del ref_model
        _clear_mem(device)

        for canon in norm_variants:
            if canon == "FP8Dense":
                continue
            if canon not in VARIANT_SPECS:
                raise ValueError(
                    f"unsupported Inkling variant {canon!r}; expected one of {tuple(VARIANT_SPECS) + ('FP8Dense',)}"
                )
            vspec = VARIANT_SPECS[canon]
            vprof = QUANT_PROFILES[vspec.quant_profile]
            cand_model, _tok_v, _ = load_inkling2_exact_from_safetensors(
                model_id=model_id,
                variant=vspec,
                prof=vprof,
                device=device,
                seed=seed,
            )
            cand_fn = _make_exact_inkling_logits_fn(cand_model, dense_fp8=False)
            res = _evaluate_candidate_against_cache(
                cand_fn,
                windows,
                ref_cache,
                model_name=INKLING_MODEL_NAME,
                variant=canon,
                ref_variant=INKLING_REF_VARIANT,
                hw_tier=hw_tier,
                corpus_source=corpus_source,
                corpus_wrapped=wrapped,
                synthetic=False,
                device=device,
                batch_size=1,
            )
            results.append(res)
            del cand_fn, cand_model
            _clear_mem(device)
    finally:
        ref_cache.close()
    return results


def _evaluate_qwen27b_target(
    *,
    variants: Sequence[str],
    model_id: str,
    num_windows: int,
    window_len: int,
    stride: int | None,
    corpus_text: str,
    corpus_source: str,
    hw_tier: str,
    device: torch.device,
    synthetic: bool,
    seed: int,
) -> list[QualityEvalResult]:
    if synthetic:
        tok = _AsciiQualityTokenizer(vocab_size=64)
        token_ids = encode_corpus_tokens(tok, corpus_text)
        windows, wrapped = build_eval_windows(
            token_ids, num_windows=num_windows, window_len=window_len, stride=stride
        )
        ref_model = _SyntheticQwen27BQualityModel(vocab_size=64, hidden=32, seed=seed).to(device).eval()
        batch_sz = min(32, len(windows))
        ref_cache = _collect_reference_cache(ref_model, windows, device=device, batch_size=batch_sz)
        results: list[QualityEvalResult] = []
        try:
            for v_idx, variant in enumerate(variants):
                canon = normalize_variant_name(variant)
                cand_model = _quantize_synthetic_qwen27b(
                    ref_model, canon, trellis_depth=6, seed=seed + 200 * (v_idx + 1)
                ).to(device).eval()
                res = _evaluate_candidate_against_cache(
                    cand_model,
                    windows,
                    ref_cache,
                    model_name=QWEN27B_MODEL_NAME,
                    variant=canon,
                    ref_variant=QWEN27B_REF_VARIANT,
                    hw_tier=hw_tier,
                    corpus_source=corpus_source,
                    corpus_wrapped=wrapped,
                    synthetic=True,
                    device=device,
                    batch_size=batch_sz,
                )
                results.append(res)
                del cand_model
        finally:
            ref_cache.close()
        return results

    # Live Qwen3.8-27B evaluation: BF16 reference vs CPTC-4b / CPTC-3b / CPTC-2b.
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from benchmarks.bench_b64_and_hy4_flash import _load_live_qwen38_27b

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    token_ids = encode_corpus_tokens(tok, corpus_text)
    windows, wrapped = build_eval_windows(
        token_ids, num_windows=num_windows, window_len=window_len, stride=stride
    )

    ref_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=ref_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device).eval()
    ref_cache = _collect_reference_cache(ref_model, windows, device=device, batch_size=1)
    del ref_model
    _clear_mem(device)

    bit_map = {"CPTC-4b": 4, "CPTC-3b": 3, "CPTC-2b": 2}
    results = []
    try:
        for variant in variants:
            canon = normalize_variant_name(variant)
            if canon not in bit_map:
                raise ValueError(
                    f"unsupported Qwen3.8-27B variant {variant!r}; expected one of {tuple(bit_map)}"
                )
            bits = bit_map[canon]
            cand_model, _tok_v = _load_live_qwen38_27b(model_id, bits, device)
            cand_fn = _make_hybrid_runner_logits_fn(
                cand_model, tok, window_len=window_len, kv_mode="r4kv"
            )
            res = _evaluate_candidate_against_cache(
                cand_fn,
                windows,
                ref_cache,
                model_name=QWEN27B_MODEL_NAME,
                variant=canon,
                ref_variant=QWEN27B_REF_VARIANT,
                hw_tier=hw_tier,
                corpus_source=corpus_source,
                corpus_wrapped=wrapped,
                synthetic=False,
                device=device,
                batch_size=1,
            )
            results.append(res)
            del cand_fn, cand_model
            _clear_mem(device)
    finally:
        ref_cache.close()
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fast standalone 32-window WikiText-2 PPL, KLD-vs-reference, and top-1 "
            "agreement evaluator for Frontier Showdown #2 quantized models."
        )
    )
    parser.add_argument(
        "--target",
        choices=("inkling", "qwen38_27b", "both"),
        default="inkling",
        help="Target model architecture to evaluate (default: inkling)",
    )
    parser.add_argument(
        "--variants",
        default=None,
        help=(
            "Comma-separated variants to evaluate. Defaults: "
            "CPTC-13GB,CPTC-8.3GB,L4-13GB,L4-8.3GB for inkling; "
            "CPTC-4b,CPTC-3b,CPTC-2b for qwen38_27b."
        ),
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional HF repo ID or local path overriding the target default",
    )
    parser.add_argument(
        "--num-windows",
        type=int,
        default=32,
        help="Number of evaluation windows (default: 32)",
    )
    parser.add_argument(
        "--window-len",
        type=int,
        default=512,
        help="Token length per evaluation window (default: 512)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Token stride between windows (default: window-len, non-overlapping)",
    )
    parser.add_argument(
        "--corpus-file",
        default=None,
        help="Optional local text file (e.g., cached wiki.test.raw) for evaluation",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable network downloads when searching for WikiText-2 test split",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run tiny deterministic synthetic architecture(s) on CPU for fast automated testing",
    )
    parser.add_argument(
        "--hw-tier",
        default=None,
        help="Hardware tier label recorded in JSON output (auto-detected if omitted)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device (default: auto)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for synthetic model initialization and quantization",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write clean JSON evaluation report atomically",
    )
    return parser.parse_args(argv)


def run_quality_eval(
    *,
    target: str = "inkling",
    variants: str | Sequence[str] | None = None,
    model_id: str | None = None,
    num_windows: int = 32,
    window_len: int = 512,
    stride: int | None = None,
    corpus_file: str | Path | None = None,
    offline: bool = False,
    synthetic: bool = False,
    hw_tier: str | None = None,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    dev = resolve_device("cpu" if (synthetic and device == "auto") else device)
    tier = detect_hw_tier(hw_tier)
    if synthetic and hw_tier is None and dev.type == "cpu":
        tier = "cpu_ddr5"

    corpus_text, corpus_source = load_eval_corpus(
        corpus_file=corpus_file,
        offline=offline,
        synthetic=synthetic,
    )

    if isinstance(variants, str) or variants is None:
        raw_variants = variants
    else:
        raw_variants = ",".join(variants)

    all_results: list[QualityEvalResult] = []
    if target in ("inkling", "both"):
        ink_variants = parse_variants_arg(
            raw_variants if target == "inkling" else None,
            INKLING_DEFAULT_VARIANTS,
        )
        ink_mid = model_id if (model_id and target == "inkling") else DEFAULT_INKLING_MODEL_ID
        all_results.extend(
            _evaluate_inkling_target(
                variants=ink_variants,
                model_id=ink_mid,
                num_windows=num_windows,
                window_len=window_len,
                stride=stride,
                corpus_text=corpus_text,
                corpus_source=corpus_source,
                hw_tier=tier,
                device=dev,
                synthetic=synthetic,
                seed=seed,
            )
        )

    if target in ("qwen38_27b", "both"):
        q_variants = parse_variants_arg(
            raw_variants if target == "qwen38_27b" else None,
            QWEN27B_DEFAULT_VARIANTS,
        )
        q_mid = model_id if (model_id and target == "qwen38_27b") else DEFAULT_QWEN27B_MODEL_ID
        all_results.extend(
            _evaluate_qwen27b_target(
                variants=q_variants,
                model_id=q_mid,
                num_windows=num_windows,
                window_len=window_len,
                stride=stride,
                corpus_text=corpus_text,
                corpus_source=corpus_source,
                hw_tier=tier,
                device=dev,
                synthetic=synthetic,
                seed=seed,
            )
        )

    result_dicts = [r.to_dict() for r in all_results]
    total_elapsed = round(time.perf_counter() - t_start, 4)

    payload: dict[str, Any] = {
        "target": target,
        "model": all_results[0].model if len({r.model for r in all_results}) == 1 else "multi",
        "hw_tier": tier,
        "corpus_source": corpus_source,
        "windows_evaluated": int(num_windows),
        "window_len": int(window_len),
        "tokens_evaluated": int(all_results[0].tokens_evaluated) if all_results else 0,
        "synthetic": bool(synthetic),
        "total_elapsed_s": total_elapsed,
        "results": result_dicts,
    }
    if len(result_dicts) == 1:
        r0 = result_dicts[0]
        payload.update(
            {
                "variant": r0["variant"],
                "ref_variant": r0["ref_variant"],
                "wikitext2_ppl": r0["wikitext2_ppl"],
                "ref_ppl": r0["ref_ppl"],
                "delta_ppl": r0["delta_ppl"],
                "kld_vs_ref": r0["kld_vs_ref"],
                "top1_agreement": r0["top1_agreement"],
            }
        )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run_quality_eval(
        target=args.target,
        variants=args.variants,
        model_id=args.model_id,
        num_windows=args.num_windows,
        window_len=args.window_len,
        stride=args.stride,
        corpus_file=args.corpus_file,
        offline=args.offline,
        synthetic=args.synthetic,
        hw_tier=args.hw_tier,
        device=args.device,
        seed=args.seed,
    )
    if args.out_json:
        _atomic_write_json(args.out_json, payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
