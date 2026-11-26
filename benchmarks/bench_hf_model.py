"""End-to-end Hugging Face LLM benchmark: WikiText-2 PPL, KLD, Top-1 agreement, and Trellis-QLoRA.

Supports pure text CausalLMs (SmolLM2, Qwen3, Llama-3) and multimodal VLMs whose language
backbone is quantized while skipping vision/audio towers (Qwen3.5, Qwen3.8, Gemma 4).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.fused import fused_chunked_cross_entropy
from mate.hf import DEFAULT_SKIP_NAMES, attach_trellis_qlora, quantize_model
from mate.moe import RoleQuantPolicy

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
    orig_dtype = w.dtype
    levels = NF4_LEVELS.to(device=w.device)
    flat_all = w.detach().to(torch.float32).reshape(-1)
    rem = flat_all.numel() % block
    if rem != 0:
        flat_all = F.pad(flat_all, (0, block - rem))
    flat = flat_all.reshape(-1, block)
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    wn = flat / amax
    # Chunk over blocks to avoid large temporary [N, 16] allocations on 8B-27B layers.
    out = torch.empty_like(flat)
    step = 65536
    for i in range(0, flat.shape[0], step):
        sub = wn[i : i + step]
        idx = torch.argmin((sub.unsqueeze(-1) - levels).abs(), dim=-1)
        out[i : i + step] = levels[idx] * amax[i : i + step]
    res = out.reshape(-1)[: w.numel()].reshape(orig_shape)
    return res.to(orig_dtype)


def apply_nf4_baseline(
    model: nn.Module,
    target_prefix: str | None = None,
    layer_filter=None,
    skip_names: tuple[str, ...] = DEFAULT_SKIP_NAMES,
) -> int:
    total_bytes = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if any(s in name for s in skip_names):
                continue
            if target_prefix is not None and not name.startswith(target_prefix):
                continue
            if layer_filter is not None and not layer_filter(name):
                continue
            mod.weight.copy_(nf4_quantize_tensor(mod.weight))
            # NF4 storage: 4 bits/weight + 1 FP32 scale per 64 weights = 4.5 bpw
            total_bytes += int(mod.weight.numel() * 4.5 / 8)
    return total_bytes


def load_hf_model(
    model_id: str,
    dtype: torch.dtype,
    device: torch.device,
    trust_remote_code: bool = False,
    offload_vision: bool = False,
) -> nn.Module:
    from transformers import AutoModelForCausalLM

    kwargs = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": trust_remote_code,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()
    model = model.to(device)
    if offload_vision and device.type == "cuda":
        for attr in ("visual", "vision_tower", "vision_model", "audio_tower", "multi_modal_projector", "mm_projector"):
            sub = getattr(model, attr, None)
            if isinstance(sub, nn.Module):
                sub.to("cpu")
            inner = getattr(model, "model", None)
            if isinstance(inner, nn.Module):
                sub2 = getattr(inner, attr, None)
                if isinstance(sub2, nn.Module):
                    sub2.to("cpu")
        torch.cuda.empty_cache()
    return model


def build_eval_chunks(
    tok,
    dataset_name: str,
    seq_len: int,
    eval_tokens: int,
    cal_chunks: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return (eval_chunks, cal_chunks), each tensor of shape [1, L] on CPU."""
    if dataset_name == "builtin":
        enc = tok(EVAL_TEXTS, return_tensors="pt", padding=True, truncation=True, max_length=64)
        ids = enc["input_ids"]
        chunks = [ids[i : i + 1] for i in range(ids.shape[0])]
        return chunks, chunks

    from datasets import load_dataset

    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    test_text = "\n\n".join(t for t in ds_test["text"] if t.strip())
    test_ids = tok(test_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_eval = max(1, min(eval_tokens // seq_len, test_ids.numel() // seq_len))
    eval_list = [test_ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_eval)]

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    train_text = "\n\n".join(t for t in ds_train["text"][:400] if t.strip())
    train_ids = tok(train_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_cal = max(1, min(cal_chunks, train_ids.numel() // seq_len))
    cal_list = [train_ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_cal)]
    return eval_list, cal_list


def eval_logits_ppl(model: nn.Module, input_ids: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Single-batch helper kept for compatibility with existing scripts."""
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


def evaluate_chunks(
    model: nn.Module,
    chunks: list[torch.Tensor],
    device: torch.device,
    ref_log_probs: list[torch.Tensor] | None = None,
    ref_top1: list[torch.Tensor] | None = None,
    kld_chunks: int = 4,
) -> dict[str, object]:
    """Evaluate exact PPL over all chunks plus KLD and Top-1 agreement on the first kld_chunks."""
    model.eval()
    total_nll = 0.0
    total_tok = 0
    saved_log_probs: list[torch.Tensor] = []
    saved_top1: list[torch.Tensor] = []
    kl_sum = 0.0
    kl_tok = 0
    top1_match = 0
    top1_tok = 0

    with torch.no_grad():
        for idx, chunk in enumerate(chunks):
            ids = chunk.to(device)
            logits = model(input_ids=ids).logits[:, :-1, :].to(torch.float32)
            targets = ids[:, 1:]
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tok += int(targets.numel())

            if idx < kld_chunks:
                q_log = F.log_softmax(logits, dim=-1)
                q_top1 = logits.argmax(dim=-1)
                if ref_log_probs is None:
                    saved_log_probs.append(q_log.to(torch.float16).cpu())
                    saved_top1.append(q_top1.cpu())
                else:
                    p_log = ref_log_probs[idx].to(device=device, dtype=torch.float32)
                    p = p_log.exp()
                    kl = torch.sum(p * (p_log - q_log), dim=-1)
                    kl_sum += float(kl.sum().item())
                    kl_tok += int(kl.numel())
                    assert ref_top1 is not None
                    p_top1 = ref_top1[idx].to(device=device)
                    top1_match += int((q_top1 == p_top1).sum().item())
                    top1_tok += int(p_top1.numel())

    ppl = float(math.exp(min(total_nll / max(1, total_tok), 20.0)))
    res: dict[str, object] = {
        "ppl": ppl,
        "eval_tokens": total_tok,
    }
    if ref_log_probs is None:
        res["ref_log_probs"] = saved_log_probs
        res["ref_top1"] = saved_top1
    else:
        res["kl"] = kl_sum / max(1, kl_tok)
        res["top1_acc"] = (top1_match / max(1, top1_tok)) * 100.0
    return res


def _run_qlora_proof(
    model: nn.Module,
    train_ids: torch.Tensor,
    steps: int,
    device: torch.device,
) -> dict[str, object]:
    trainable, qlora_base_bytes = attach_trellis_qlora(
        model, r=8, alpha=16.0, target_suffixes=("q_proj", "v_proj", "down_proj")
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
    print(
        f"\nTrellis-QLoRA fine-tune ({steps} steps, trainable={trainable:,} params, "
        f"frozen_base={qlora_base_bytes / (1024 * 1024):.2f} MB)",
        flush=True,
    )

    ids = train_ids.to(device)
    use_trunk = hasattr(model, "model") and hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    losses: list[float] = []
    step_times: list[float] = []
    t_ft0 = time.perf_counter()
    for step in range(steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_s0 = time.perf_counter()
        opt.zero_grad()
        if use_trunk:
            hidden = model.model(input_ids=ids).last_hidden_state
            lm_w = model.lm_head.weight.detach()
            if hidden.shape[-1] == lm_w.shape[-1]:
                loss = fused_chunked_cross_entropy(
                    hidden[:, :-1, :].contiguous(),
                    lm_w,
                    ids[:, 1:].contiguous(),
                    chunk_size=16,
                )
            else:
                out = model(input_ids=ids, labels=ids)
                loss = out.loss
        else:
            out = model(input_ids=ids, labels=ids)
            loss = out.loss
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times.append((time.perf_counter() - t_s0) * 1000.0)
        losses.append(float(loss.detach()))
        if step in (0, steps // 2, steps - 1):
            print(
                f"  step {step + 1:2d}/{steps}: loss={losses[-1]:.4f} ({step_times[-1]:.1f} ms)",
                flush=True,
            )

    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    else:
        peak_vram_mb = 0.0
    ft_sec = time.perf_counter() - t_ft0
    steady_ms = (
        sum(step_times[1:]) / len(step_times[1:]) if len(step_times) > 1 else step_times[0]
    )
    print(
        f"Trellis-QLoRA done in {ft_sec:.1f}s | loss {losses[0]:.4f} -> {losses[-1]:.4f} | "
        f"steady={steady_ms:.1f} ms/step"
        + (f" | peak VRAM={peak_vram_mb:.1f} MB" if peak_vram_mb > 0 else ""),
        flush=True,
    )
    return {
        "steps": steps,
        "trainable_params": trainable,
        "frozen_base_mb": round(qlora_base_bytes / (1024 * 1024), 2),
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "elapsed_sec": round(ft_sec, 2),
        "first_step_ms": round(step_times[0], 2),
        "steady_ms_per_step": round(steady_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


def _parse_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--layers", type=int, default=4, help="Leading decoder blocks to quantize (0 = all)")
    p.add_argument("--bits", type=int, default=3, help="Single bitwidth when --bits-list is not given")
    p.add_argument("--bits-list", default="", help="Comma-separated bitwidths, e.g. '4,3,2'")
    p.add_argument("--target-bpw-list", default="", help="Comma-separated dynamic mixed-precision target bpws, e.g. '3.0,2.5'")
    p.add_argument("--routed-bits", type=int, default=2, help="Bitwidth for MoE routed experts")
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--beam", type=int, default=0)
    p.add_argument("--mode", choices=["mse", "ldlq"], default="ldlq")
    p.add_argument("--double-hadamard", action="store_true", help="Use DoubleHadamardTrellisLinear (U W V^T)")
    p.add_argument("--cal-mixture", action="store_true", help="Use multi-domain code+math+prose+chat calibration mixture")
    p.add_argument("--offload-vision", action="store_true", help="Keep skipped vision/audio towers on CPU during text eval")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--eval-dataset", choices=["builtin", "wikitext2"], default="builtin")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--eval-tokens", type=int, default=4096)
    p.add_argument("--cal-chunks", type=int, default=8)
    p.add_argument("--kld-chunks", type=int, default=4)
    p.add_argument("--steps", type=int, default=12, help="Trellis-QLoRA fine-tuning steps (0 to skip)")
    p.add_argument("--scale-tune-steps", type=int, default=0, help="Post-quantization trellis scale KL-distillation steps (0 to skip)")
    p.add_argument("--scale-tune-lr", type=float, default=5e-3, help="Learning rate for trellis scale KL distillation")
    p.add_argument("--scale-tune-lut", action="store_true", help="Also tune 64-entry CPTC LUT during scale distillation")
    p.add_argument("--skip-nf4", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    from transformers import AutoTokenizer

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dtype = _parse_dtype(args.dtype)
    target_bpw_list = (
        [float(x.strip()) for x in args.target_bpw_list.split(",") if x.strip()]
        if args.target_bpw_list
        else []
    )
    if target_bpw_list:
        run_specs: list[tuple[int, float | None]] = [(args.bits, tb) for tb in target_bpw_list]
    elif args.bits_list:
        run_specs = [(int(x.strip()), None) for x in args.bits_list.split(",") if x.strip()]
    else:
        run_specs = [(args.bits, None)]

    print(
        f"Loading {args.model} (dtype={args.dtype}, device={device}, layers={args.layers or 'all'}, "
        f"eval={args.eval_dataset}, cal_mixture={args.cal_mixture}, double_hadamard={args.double_hadamard})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    eval_chunks, cal_chunks = build_eval_chunks(
        tok, args.eval_dataset, args.seq_len, args.eval_tokens, args.cal_chunks
    )
    if args.cal_mixture:
        from mate.sensitivity import build_calibration_mixture

        cal_chunks = build_calibration_mixture(
            tok,
            seq_len=args.seq_len,
            n_chunks=args.cal_chunks,
            use_wikitext=(args.eval_dataset == "wikitext2"),
        )

    if args.layers > 0:
        markers = tuple(f".layers.{i}." for i in range(args.layers))

        def layer_filter(name: str) -> bool:
            return any(m in name for m in markers)
    else:
        layer_filter = None

    # 1. Reference unquantized evaluation
    model = load_hf_model(
        args.model,
        dtype=dtype,
        device=device,
        trust_remote_code=args.trust_remote_code,
        offload_vision=args.offload_vision,
    )
    ref_res = evaluate_chunks(model, eval_chunks, device=device, kld_chunks=args.kld_chunks)
    ref_ppl = float(ref_res["ppl"])
    ref_log_probs = ref_res["ref_log_probs"]
    ref_top1 = ref_res["ref_top1"]
    print(f"Reference {args.dtype.upper():8s} | PPL={ref_ppl:.3f} (tokens={ref_res['eval_tokens']})", flush=True)

    summary: dict[str, object] = {
        "model": args.model,
        "dtype": args.dtype,
        "device": str(device),
        "layers": args.layers or "all",
        "eval_dataset": args.eval_dataset,
        "cal_mixture": args.cal_mixture,
        "double_hadamard": args.double_hadamard,
        "eval_tokens": ref_res["eval_tokens"],
        "reference_ppl": round(ref_ppl, 4),
        "variants": [],
    }

    nf4_bytes = 0
    if not args.skip_nf4:
        nf4_bytes = apply_nf4_baseline(model, layer_filter=layer_filter)
        nf4_res = evaluate_chunks(
            model, eval_chunks, device=device,
            ref_log_probs=ref_log_probs, ref_top1=ref_top1, kld_chunks=args.kld_chunks,
        )
        print(
            f"NF4 4.50 bpw       | PPL={nf4_res['ppl']:.3f} | KL={nf4_res['kl']:.5f} | "
            f"Top1={nf4_res['top1_acc']:.2f}% | weight_mem={nf4_bytes / (1024 * 1024):.2f} MB",
            flush=True,
        )
        summary["variants"].append(
            {
                "name": "NF4 (blk=64)",
                "bpw": 4.50,
                "weight_mb": round(nf4_bytes / (1024 * 1024), 2),
                "ppl": round(float(nf4_res["ppl"]), 4),
                "kl": round(float(nf4_res["kl"]), 6),
                "top1_acc": round(float(nf4_res["top1_acc"]), 2),
            }
        )

    cal_tune_batches = [{"input_ids": c[:, :128]} for c in cal_chunks[:4]]
    cal_ref_log_probs = None
    if args.scale_tune_steps > 0:
        from mate.scale_tune import cache_reference_logits

        cal_ref_log_probs = cache_reference_logits(model, cal_tune_batches, device=device)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. mate CPTC-TQIR evaluation for each requested bitwidth or dynamic target_bpw
    cal_batches = [{"input_ids": c.to(device)} for c in cal_chunks]
    qlora_summary = None

    for b_idx, (bits, target_bpw) in enumerate(run_specs):
        q_model = load_hf_model(
            args.model,
            dtype=dtype,
            device=device,
            trust_remote_code=args.trust_remote_code,
            offload_vision=args.offload_vision,
        )
        t0 = time.perf_counter()
        pol = RoleQuantPolicy(
            dense_bits=bits,
            routed_expert_bits=min(bits, args.routed_bits),
            trellis_depth=args.depth,
            beam_width=args.beam,
            compute_mode="fp32",
        )
        rep = quantize_model(
            q_model,
            policy=pol,
            mode=args.mode,
            calibration_batches=cal_batches if (args.mode == "ldlq" or target_bpw is not None) else None,
            layer_filter=layer_filter,
            seed=42,
            verbose=args.verbose,
            target_bpw=target_bpw,
            double_hadamard=args.double_hadamard,
        )
        q_sec = time.perf_counter() - t0
        if device.type == "cuda":
            torch.cuda.empty_cache()
        q_res = evaluate_chunks(
            q_model, eval_chunks, device=device,
            ref_log_probs=ref_log_probs, ref_top1=ref_top1, kld_chunks=args.kld_chunks,
        )
        vs_nf4 = (
            f", {(1.0 - rep.quantized_bytes / max(1, nf4_bytes)) * 100.0:+.1f}% vs NF4"
            if nf4_bytes > 0
            else ""
        )
        tag = f"dyn-{target_bpw:.2f}bpw" if target_bpw is not None else f"{bits}b"
        if args.double_hadamard:
            tag += "+DH"
        print(
            f"mate {tag} ({args.mode}, L={args.depth}) | PPL={q_res['ppl']:.3f} | "
            f"KL={q_res['kl']:.5f} | Top1={q_res['top1_acc']:.2f}% | "
            f"weight_mem={rep.quantized_bytes / (1024 * 1024):.2f} MB "
            f"({rep.avg_bpw:.2f} bpw{vs_nf4}) | quant_time={q_sec:.1f}s | roles={rep.by_role}"
            + (f" | hist={rep.bit_histogram}" if rep.bit_histogram else ""),
            flush=True,
        )
        variant_rec: dict[str, object] = {
            "name": f"mate {tag} ({args.mode}, L={args.depth})",
            "bits": bits if target_bpw is None else "mixed",
            "target_bpw": target_bpw,
            "bpw": round(rep.avg_bpw, 3),
            "weight_mb": round(rep.quantized_bytes / (1024 * 1024), 2),
            "ppl": round(float(q_res["ppl"]), 4),
            "kl": round(float(q_res["kl"]), 6),
            "top1_acc": round(float(q_res["top1_acc"]), 2),
            "quant_sec": round(q_sec, 1),
            "layers_quantized": rep.layers_quantized,
            "by_role": rep.by_role,
        }
        if rep.bit_histogram:
            variant_rec["bit_histogram"] = rep.bit_histogram

        if args.scale_tune_steps > 0 and cal_ref_log_probs is not None:
            from mate.scale_tune import tune_quantized_scales

            st_rep = tune_quantized_scales(
                q_model,
                cal_tune_batches,
                ref_log_probs=cal_ref_log_probs,
                steps=args.scale_tune_steps,
                lr=args.scale_tune_lr,
                tune_lut=args.scale_tune_lut,
                verbose=args.verbose,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            post_res = evaluate_chunks(
                q_model, eval_chunks, device=device,
                ref_log_probs=ref_log_probs, ref_top1=ref_top1, kld_chunks=args.kld_chunks,
            )
            print(
                f"mate {tag}+scale_tune ({args.scale_tune_steps} steps, {st_rep.elapsed_sec:.1f}s) | "
                f"PPL={post_res['ppl']:.3f} | KL={post_res['kl']:.5f} | Top1={post_res['top1_acc']:.2f}% | "
                f"cal_kl={st_rep.kl_start:.4f}->{st_rep.kl_end:.4f} (-{st_rep.kl_reduction_pct:.1f}%)",
                flush=True,
            )
            variant_rec["scale_tune"] = {
                "steps": st_rep.steps,
                "elapsed_sec": round(st_rep.elapsed_sec, 2),
                "cal_kl_start": round(st_rep.kl_start, 6),
                "cal_kl_end": round(st_rep.kl_end, 6),
                "cal_kl_reduction_pct": round(st_rep.kl_reduction_pct, 2),
                "eval_ppl": round(float(post_res["ppl"]), 4),
                "eval_kl": round(float(post_res["kl"]), 6),
                "eval_top1_acc": round(float(post_res["top1_acc"]), 2),
            }

        summary["variants"].append(variant_rec)

        # Run Trellis-QLoRA proof on the last variant if steps > 0.
        if args.steps > 0 and b_idx == len(run_specs) - 1:
            train_ids = torch.cat(eval_chunks[:2], dim=0)[:, :32] if len(eval_chunks) >= 2 else eval_chunks[0][:, :32]
            qlora_summary = _run_qlora_proof(q_model, train_ids, args.steps, device)
            summary["qlora"] = qlora_summary

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        del q_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON summary to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
