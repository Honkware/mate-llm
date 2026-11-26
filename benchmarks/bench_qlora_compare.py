"""Head-to-head benchmark: NF4 QLoRA (4.5 bpw) vs mate 3-bit and 2-bit Trellis-QLoRA."""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.fused import FusedRMSNorm, fused_chunked_cross_entropy, fused_rope, fused_swiglu
from mate.hf import attach_trellis_qlora, quantize_model
from mate.moe import RoleQuantPolicy

# Exact 16-level bitsandbytes / Unsloth NormalFloat4 (NF4) codebook.
NF4_LEVELS = torch.tensor(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
        0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
        0.7229568362236023, 1.0,
    ],
    dtype=torch.float32,
)

TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

HF_TEXTS = [
    "Fast Walsh-Hadamard transforms spread outlier weight magnitudes across subspace channels "
    "before trellis quantization so a 64-byte lookup table approaches the Gaussian rate-distortion limit.",
    "During QLoRA fine-tuning, frozen low-bit base weights stay packed in memory while low-rank "
    "adapters absorb task gradients and tile-transposed kernels avoid materializing dense matrices.",
]


class LlamaAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rope_theta: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)

        q = fused_rope(q, positions, theta=self.rope_theta)
        k = fused_rope(k, positions, theta=self.rope_theta)

        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
        )
        return self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model))


class LlamaMLP(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(fused_swiglu(self.gate_proj(x), self.up_proj(x)))


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, n_heads: int):
        super().__init__()
        self.input_layernorm = FusedRMSNorm(d_model)
        self.self_attn = LlamaAttention(d_model, n_heads)
        self.post_attention_layernorm = FusedRMSNorm(d_model)
        self.mlp = LlamaMLP(d_model, ffn_dim)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), positions)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class CompactLlamaLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 256,
        ffn_dim: int = 512,
        n_layers: int = 4,
        n_heads: int = 4,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [LlamaBlock(d_model, ffn_dim, n_heads) for _ in range(n_layers)]
        )
        self.norm = FusedRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int) -> None:
        residual_std = 0.02 / math.sqrt(2.0 * n_layers)
        with torch.no_grad():
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
            for layer in self.layers:
                for proj in (
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                    layer.mlp.gate_proj,
                    layer.mlp.up_proj,
                ):
                    nn.init.normal_(proj.weight, mean=0.0, std=0.02)
                nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=residual_std)
                nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, dtype=torch.int32, device=input_ids.device)
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, positions)
        return self.norm(h)


class NF4QLoRALinear(nn.Module):
    """Packed 4-bit NormalFloat (block=64, 4.5 bpw) base linear + trainable LoRA adapter."""

    def __init__(
        self,
        linear: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        block_size: int = 64,
    ):
        super().__init__()
        self.out_features = linear.out_features
        self.in_features = linear.in_features
        self.block_size = block_size
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)

        w = linear.weight.detach().to(torch.float32)
        if w.numel() % block_size != 0:
            raise ValueError(f"NF4 block_size={block_size} must divide numel={w.numel()}")
        flat = w.reshape(-1, block_size)
        amax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        idx = torch.argmin((flat / amax).unsqueeze(-1).sub(NF4_LEVELS).abs(), dim=-1).to(torch.uint8)
        packed = (idx[:, 0::2] & 0x0F) | ((idx[:, 1::2] & 0x0F) << 4)

        self.register_buffer("packed", packed.contiguous())
        self.register_buffer("scales", amax.squeeze(-1).contiguous())
        self.register_buffer("nf4_levels", NF4_LEVELS.clone())

        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def weight_bytes(self) -> int:
        # 4 bits/weight packed + 1 FP32 scale per 64 weights = 4.50 bpw.
        return self.packed.numel() + self.scales.numel() * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            lo = (self.packed & 0x0F).to(torch.long)
            hi = (self.packed >> 4).to(torch.long)
            idx = torch.stack((lo, hi), dim=-1).reshape(-1, self.block_size)
            w = (self.nf4_levels[idx] * self.scales.unsqueeze(-1)).reshape(
                self.out_features, self.in_features
            )
        base_out = F.linear(x, w.to(x.dtype), self.bias)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


@dataclass(slots=True)
class RunResult:
    label: str
    base_bytes: int
    base_params: int
    trainable_params: int
    quant_sec: float
    avg_step_ms: float
    losses: list[float]

    @property
    def bpw(self) -> float:
        return (self.base_bytes * 8.0) / max(1, self.base_params)


def _set_submodule(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], mod)


def _apply_nf4_qlora(
    model: nn.Module,
    r: int,
    alpha: float,
    layer_filter=None,
) -> tuple[int, int, int]:
    for p in model.parameters():
        p.requires_grad = False

    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if not name.endswith(TARGET_SUFFIXES):
            continue
        if layer_filter is not None and not layer_filter(name):
            continue
        targets.append((name, mod))

    base_bytes = 0
    base_params = 0
    for name, lin in targets:
        wrapped = NF4QLoRALinear(lin, r=r, alpha=alpha)
        base_bytes += wrapped.weight_bytes()
        base_params += lin.weight.numel()
        _set_submodule(model, name, wrapped)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, base_bytes, base_params


def _make_synthetic_batch(vocab_size: int, batch_size: int, seq_len: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    motifs = torch.randint(0, vocab_size, (6, 8), generator=gen)
    rows: list[torch.Tensor] = []
    for b in range(batch_size):
        seq = torch.empty(seq_len, dtype=torch.long)
        pos = 0
        step = b
        while pos < seq_len:
            chunk = motifs[step % motifs.shape[0]]
            take = min(chunk.numel(), seq_len - pos)
            seq[pos : pos + take] = chunk[:take]
            pos += take
            step += 1
        rows.append(seq)
    return torch.stack(rows, dim=0)


def _train_qlora(
    model: nn.Module,
    input_ids: torch.Tensor,
    steps: int,
    lr: float,
    is_hf: bool,
) -> tuple[list[float], float]:
    model.train()
    lm_w = model.lm_head.weight.detach()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    targets = input_ids[:, 1:].contiguous()

    losses: list[float] = []
    step_times_ms: list[float] = []
    for _ in range(steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        if is_hf:
            hidden = model.model(input_ids=input_ids).last_hidden_state
        else:
            hidden = model.forward_hidden(input_ids)
        loss = fused_chunked_cross_entropy(
            hidden[:, :-1, :].contiguous(),
            lm_w,
            targets,
            chunk_size=16,
        )
        loss.backward()
        opt.step()
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        losses.append(float(loss.detach()))

    avg_ms = sum(step_times_ms) / max(1, len(step_times_ms))
    return losses, avg_ms


def _run_benchmark(args: argparse.Namespace) -> list[RunResult]:
    is_hf = args.mode == "hf"
    layer_filter = None

    if is_hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Mode: hf | model={args.hf_model} | quantized_layers={args.hf_layers} | steps={args.steps}")
        tok = AutoTokenizer.from_pretrained(args.hf_model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(args.hf_model, dtype=torch.float32)
        enc = tok(HF_TEXTS, return_tensors="pt", padding=True, truncation=True, max_length=32)
        input_ids = enc["input_ids"]
        prefixes = tuple(f"model.layers.{i}." for i in range(args.hf_layers))

        def layer_filter(name: str) -> bool:
            return name.startswith(prefixes)
    else:
        torch.manual_seed(args.seed)
        base_model = CompactLlamaLM(
            vocab_size=512,
            d_model=256,
            ffn_dim=512,
            n_layers=4,
            n_heads=4,
        )
        input_ids = _make_synthetic_batch(
            vocab_size=512,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed + 1,
        )
        print(
            f"Mode: synthetic | 4-layer Llama LM (d=256, ffn=512, vocab=512) | "
            f"batch={args.batch_size}x{args.seq_len} | depth={args.depth} | "
            f"LoRA r={args.lora_r} alpha={args.lora_alpha:.0f} | steps={args.steps}"
        )

    base_params = sum(
        mod.weight.numel()
        for name, mod in base_model.named_modules()
        if isinstance(mod, nn.Linear)
        and name.endswith(TARGET_SUFFIXES)
        and (layer_filter is None or layer_filter(name))
    )

    results: list[RunResult] = []

    # 1. NF4 QLoRA (4.50 bpw)
    nf4_model = copy.deepcopy(base_model)
    t_q0 = time.perf_counter()
    torch.manual_seed(args.seed + 100)
    nf4_trainable, nf4_bytes, nf4_params = _apply_nf4_qlora(
        nf4_model, r=args.lora_r, alpha=args.lora_alpha, layer_filter=layer_filter
    )
    nf4_q_sec = time.perf_counter() - t_q0
    nf4_losses, nf4_ms = _train_qlora(nf4_model, input_ids, args.steps, args.lr, is_hf)
    results.append(
        RunResult(
            label="NF4 QLoRA (4.50 bpw)",
            base_bytes=nf4_bytes,
            base_params=nf4_params,
            trainable_params=nf4_trainable,
            quant_sec=nf4_q_sec,
            avg_step_ms=nf4_ms,
            losses=nf4_losses,
        )
    )
    del nf4_model

    # 2. mate 3-bit and 2-bit Trellis-QLoRA
    for bits in (3, 2):
        q_model = copy.deepcopy(base_model)
        t_q0 = time.perf_counter()
        pol = RoleQuantPolicy(dense_bits=bits, trellis_depth=args.depth, compute_mode="fp32")
        quantize_model(q_model, policy=pol, mode="mse", layer_filter=layer_filter, seed=args.seed)
        torch.manual_seed(args.seed + 100)
        trainable, q_bytes = attach_trellis_qlora(
            q_model, r=args.lora_r, alpha=args.lora_alpha, target_suffixes=TARGET_SUFFIXES
        )
        q_sec = time.perf_counter() - t_q0
        losses, avg_ms = _train_qlora(q_model, input_ids, args.steps, args.lr, is_hf)
        results.append(
            RunResult(
                label=f"mate {bits}-bit Trellis-QLoRA",
                base_bytes=q_bytes,
                base_params=base_params,
                trainable_params=trainable,
                quant_sec=q_sec,
                avg_step_ms=avg_ms,
                losses=losses,
            )
        )
        del q_model

    return results


def _print_report(results: list[RunResult], total_sec: float) -> None:
    nf4_bytes = results[0].base_bytes
    print("\nSummary")
    print("-" * 109)
    print(
        f"{'Method':28s} | {'Base Weight Mem':20s} | {'BPW':5s} | {'vs NF4':>8s} | "
        f"{'Loss (1 -> N)':17s} | {'ms/step':>8s} | {'Quant':>6s}"
    )
    print("-" * 109)
    for r in results:
        kb = r.base_bytes / 1024.0
        mb = r.base_bytes / (1024.0 * 1024.0)
        saving_pct = (1.0 - r.base_bytes / max(1, nf4_bytes)) * 100.0
        sav_str = "baseline" if r is results[0] else f"-{saving_pct:.1f}%"
        loss_str = f"{r.losses[0]:.4f} -> {r.losses[-1]:.4f}"
        print(
            f"{r.label:28s} | {kb:7.1f} KB ({mb:4.2f} MB) | {r.bpw:5.2f} | {sav_str:>8s} | "
            f"{loss_str:17s} | {r.avg_step_ms:8.2f} | {r.quant_sec:5.2f}s"
        )
    print("-" * 109)
    print(
        f"Base params: {results[0].base_params:,} | Trainable LoRA params: {results[0].trainable_params:,} | "
        f"Total wall time: {total_sec:.2f}s"
    )

    print("\nStep-by-step training loss")
    print("-" * 64)
    print(f"{'Step':>4s} | {'NF4 (4.50 bpw)':>16s} | {'mate 3-bit':>16s} | {'mate 2-bit':>16s}")
    print("-" * 64)
    n_steps = len(results[0].losses)
    for s in range(n_steps):
        print(
            f"{s + 1:4d} | {results[0].losses[s]:16.4f} | "
            f"{results[1].losses[s]:16.4f} | {results[2].losses[s]:16.4f}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Compare NF4 QLoRA vs mate 3-bit and 2-bit Trellis-QLoRA.")
    p.add_argument("--mode", choices=["synthetic", "hf"], default="synthetic")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--hf-model", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--hf-layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.perf_counter()
    results = _run_benchmark(args)
    _print_report(results, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
