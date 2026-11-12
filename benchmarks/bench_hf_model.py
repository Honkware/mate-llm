"""End-to-end Hugging Face LLM proof: KL divergence, perplexity, and Trellis-QLoRA fine-tuning.

Uses HuggingFaceTB/SmolLM2-135M (135M Llama-family model) by default so it runs cleanly
on CPU, comparing FP32 reference, NF4 4-bit baseline, and loom CPTC-TQIR (2b/3b/4b).
"""
from __future__ import annotations

import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from loom.fused import fused_chunked_cross_entropy
from loom.hf import attach_trellis_qlora, quantize_model
from loom.moe import RoleQuantPolicy

EVAL_TEXTS = [
    "Fast Walsh-Hadamard transforms spread outlier weight magnitudes across subspace channels "
    "before trellis quantization so a 64-byte lookup table approaches the Gaussian rate-distortion limit.",
    "During QLoRA fine-tuning, frozen low-bit base weights stay packed in memory while low-rank "
    "adapters absorb task gradients and tile-transposed kernels avoid materializing dense matrices.",
    "In mixture-of-experts architectures, routed specialist experts tolerate aggressive two-bit "
    "compression while shared experts carry higher activation kurtosis and benefit from eight bits.",
    "Structured rotations combining Walsh-Hadamard butterflies with block-diagonal SO(4) quaternion "
    "double covers preserve inner products and allow attention directly over packed three-bit KV caches.",
]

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


def nf4_quantize_tensor(w: torch.Tensor, block: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    flat = w.detach().to(torch.float32).reshape(-1, block)
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    wn = flat / amax
    idx = torch.argmin((wn.unsqueeze(-1) - NF4_LEVELS).abs(), dim=-1)
    return (NF4_LEVELS[idx] * amax).reshape(orig_shape)


def apply_nf4_baseline(model: nn.Module, target_prefix: str) -> int:
    total_bytes = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and name.startswith(target_prefix):
                mod.weight.copy_(nf4_quantize_tensor(mod.weight))
                # NF4 storage: 4 bits/weight + 1 FP32 scale per 64 weights = 4.5 bpw
                total_bytes += int(mod.weight.numel() * 4.5 / 8)
    return total_bytes


def eval_logits_ppl(model: nn.Module, input_ids: torch.Tensor) -> tuple[torch.Tensor, float]:
    model.eval()
    with torch.no_grad():
        out = model(input_ids=input_ids)
        logits = out.logits[:, :-1, :].to(torch.float32)
        targets = input_ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, float(math.exp(min(float(loss), 20.0)))


def kl_divergence_from_ref(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    p_log = F.log_softmax(ref_logits, dim=-1)
    q_log = F.log_softmax(test_logits, dim=-1)
    p = p_log.exp()
    kl = torch.sum(p * (p_log - q_log), dim=-1)
    return float(kl.mean())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--layers", type=int, default=4, help="Number of leading decoder blocks to quantize")
    p.add_argument("--bits", type=int, default=3)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--mode", choices=["mse", "ldlq"], default="ldlq")
    p.add_argument("--steps", type=int, default=12, help="Trellis-QLoRA fine-tuning steps")
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    base_model.eval()

    enc = tok(EVAL_TEXTS, return_tensors="pt", padding=True, truncation=True, max_length=64)
    input_ids = enc["input_ids"]
    ref_logits, ref_ppl = eval_logits_ppl(base_model, input_ids)
    print(f"Reference FP32 | PPL={ref_ppl:.3f}")

    layer_prefixes = tuple(f"model.layers.{i}." for i in range(args.layers))

    def layer_filter(name: str) -> bool:
        return name.startswith(layer_prefixes)

    # 1. NF4 4-bit baseline over the exact same layers
    nf4_model = copy.deepcopy(base_model)
    nf4_bytes = 0
    for pref in layer_prefixes:
        nf4_bytes += apply_nf4_baseline(nf4_model, pref)
    nf4_logits, nf4_ppl = eval_logits_ppl(nf4_model, input_ids)
    nf4_kl = kl_divergence_from_ref(ref_logits, nf4_logits)
    print(
        f"NF4 4.5bpw     | PPL={nf4_ppl:.3f} | KL={nf4_kl:.5f} | "
        f"weight_mem={nf4_bytes / (1024 * 1024):.2f} MB"
    )
    del nf4_model

    # 2. loom CPTC-TQIR quantization over the same layers
    q_model = copy.deepcopy(base_model)
    t0 = time.perf_counter()
    pol = RoleQuantPolicy(dense_bits=args.bits, trellis_depth=args.depth, compute_mode="fp32")
    cal_batches = [{"input_ids": input_ids[i : i + 1]} for i in range(input_ids.shape[0])]
    rep = quantize_model(
        q_model,
        policy=pol,
        mode=args.mode,
        calibration_batches=cal_batches if args.mode == "ldlq" else None,
        layer_filter=layer_filter,
        seed=42,
    )
    q_sec = time.perf_counter() - t0
    q_logits, q_ppl = eval_logits_ppl(q_model, input_ids)
    q_kl = kl_divergence_from_ref(ref_logits, q_logits)
    mem_saving_vs_nf4 = (1.0 - rep.quantized_bytes / max(1, nf4_bytes)) * 100.0
    print(
        f"loom {args.bits}b ({args.mode}, L={args.depth}) | PPL={q_ppl:.3f} | KL={q_kl:.5f} | "
        f"weight_mem={rep.quantized_bytes / (1024 * 1024):.2f} MB ({rep.avg_bpw:.2f} bpw, "
        f"{mem_saving_vs_nf4:+.1f}% vs NF4) | quant_time={q_sec:.1f}s"
    )

    # 3. Trellis-QLoRA fine-tuning proof using Mojo fused backward dX + fused chunked CE
    trainable, qlora_base_bytes = attach_trellis_qlora(
        q_model, r=8, alpha=16.0, target_suffixes=("q_proj", "v_proj", "down_proj")
    )
    opt = torch.optim.AdamW([p for p in q_model.parameters() if p.requires_grad], lr=2e-3)
    print(
        f"\nTrellis-QLoRA fine-tune ({args.steps} steps, trainable={trainable:,} params, "
        f"frozen_base={qlora_base_bytes / (1024 * 1024):.2f} MB)"
    )

    train_ids = input_ids[:2, :32]
    lm_w = q_model.lm_head.weight.detach()
    losses: list[float] = []
    t_ft0 = time.perf_counter()
    for step in range(args.steps):
        opt.zero_grad()
        # Run transformer trunk to get final hidden states, then Mojo fused chunked CE.
        hidden = q_model.model(input_ids=train_ids).last_hidden_state
        loss = fused_chunked_cross_entropy(
            hidden[:, :-1, :].contiguous(),
            lm_w,
            train_ids[:, 1:].contiguous(),
            chunk_size=16,
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step in (0, args.steps // 2, args.steps - 1):
            print(f"  step {step + 1:2d}/{args.steps}: loss={losses[-1]:.4f}")
    ft_sec = time.perf_counter() - t_ft0
    print(f"Trellis-QLoRA done in {ft_sec:.1f}s | loss {losses[0]:.4f} -> {losses[-1]:.4f}")


if __name__ == "__main__":
    main()
