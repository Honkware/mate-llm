"""Spec-Bench throughput & speculative decoding benchmark for MATE.

Evaluates base decode, built-in Native MTP, and external drafters (e.g.
``z-lab/Qwen3.8-27B-DFlash2``) across the 6 Spec-Bench categories (MT-Bench,
Translation, Summarization, QA, Math Reasoning, RAG).

Examples:
    # Direct GPU runner with Native MTP (greedy, thinking off, 256 tokens/turn):
    python benchmarks/bench_spec_bench.py \
        --model Honkware/Qwen3.8-27B-MATE-3b \
        --speculative native_mtp --max-draft-tokens 3

    # Direct GPU runner with DFlash2:
    python benchmarks/bench_spec_bench.py \
        --model Honkware/Qwen3.8-27B-MATE-3b \
        --draft-model z-lab/Qwen3.8-27B-DFlash2 \
        --speculative auto --max-draft-tokens 7

    # Against a running `mate serve` instance:
    python benchmarks/bench_spec_bench.py \
        --base-url http://127.0.0.1:8080/v1 \
        --model Honkware/Qwen3.8-27B-MATE-3b
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

SPEC_BENCH_URL = (
    "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
)

FALLBACK_PROMPTS: list[dict] = [
    {
        "question_id": 1,
        "category": "writing",
        "turns": [
            "Write a clear, well-structured technical explanation of how speculative decoding accelerates autoregressive language models without changing the output distribution."
        ],
    },
    {
        "question_id": 2,
        "category": "coding",
        "turns": [
            "Write a Python implementation of an LRU cache with O(1) get and put operations using a doubly linked list and a hash map, plus unit tests."
        ],
    },
    {
        "question_id": 3,
        "category": "math_reasoning",
        "turns": [
            "A train leaves Station A at 60 km/h and another leaves Station B 300 km away at 90 km/h heading toward each other. A bird flies back and forth between them at 120 km/h until they meet. How far does the bird fly? Show each step."
        ],
    },
    {
        "question_id": 4,
        "category": "summarization",
        "turns": [
            "Summarize the trade-offs between post-training vector quantization, scalar INT4 quantization, and KV-cache compression for single-GPU local LLM inference."
        ],
    },
]


def load_spec_bench_questions(
    dataset_path: str | None = None,
    categories: list[str] | None = None,
    max_questions: int | None = None,
) -> list[dict]:
    if dataset_path:
        path = Path(dataset_path)
    else:
        cache_dir = Path.home() / ".cache" / "mate"
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / "spec_bench_question.jsonl"
        if not path.exists():
            try:
                urllib.request.urlretrieve(SPEC_BENCH_URL, path)
            except OSError as exc:
                print(f"[spec-bench] Could not download Spec-Bench ({exc}); using built-in fallback prompts.")
                rows = list(FALLBACK_PROMPTS)
                return rows[:max_questions] if max_questions else rows

    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if categories and item.get("category") not in categories:
                continue
            rows.append(item)
            if max_questions and len(rows) >= max_questions:
                break
    return rows


def format_chat_prompt(tokenizer, messages: list[dict], *, enable_thinking: bool) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            return tokenizer.apply_chat_template(
                messages, enable_thinking=enable_thinking, **kwargs
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def run_direct(args: argparse.Namespace, questions: list[dict]) -> dict:
    import torch

    from mate.hf import load_quantized_model
    from mate.hybrid_decode import HybridFastDecodeRunner

    include_mtp = args.draft_model is None and args.speculative in ("auto", "native_mtp")
    t_load0 = time.perf_counter()
    model, tok = load_quantized_model(
        args.model,
        device=args.device,
        dtype=torch.bfloat16,
        include_mtp=include_mtp,
    )
    load_s = time.perf_counter() - t_load0

    runner = HybridFastDecodeRunner(
        model,
        tokenizer=tok,
        max_seq_len=args.max_seq_len,
        kv_mode=args.kv_mode,
        use_cuda_graph=not args.no_cuda_graph,
        draft_model=args.draft_model,
    )

    # Warmup CUDA graphs and drafter buffers before timing.
    warm_prompt = format_chat_prompt(
        tok, [{"role": "user", "content": "Hello, explain gravity briefly."}], enable_thinking=args.enable_thinking
    )
    warm_ids = tok(warm_prompt, return_tensors="pt").input_ids.to(args.device)
    _ = runner.generate(
        warm_ids,
        max_new_tokens=16,
        temperature=args.temperature,
        speculative=args.speculative,
        max_draft_tokens=args.max_draft_tokens,
    )

    cat_tokens: dict[str, int] = defaultdict(int)
    cat_time: dict[str, float] = defaultdict(float)
    cat_dec_time: dict[str, float] = defaultdict(float)
    total_tokens = 0
    total_time = 0.0
    total_decode_time = 0.0
    total_accepted = 0
    total_rounds = 0
    turn_count = 0

    for q_idx, item in enumerate(questions):
        cat = str(item.get("category", "unknown"))
        messages: list[dict] = []
        raw_turns = list(item.get("turns", []))
        turns_iter = raw_turns[:1] if args.first_turn_only else raw_turns
        for turn_text in turns_iter:
            messages.append({"role": "user", "content": str(turn_text)})
            prompt = format_chat_prompt(tok, messages, enable_thinking=args.enable_thinking)
            inp = tok(prompt, return_tensors="pt").input_ids.to(args.device)
            if inp.shape[1] + args.max_new_tokens > args.max_seq_len:
                inp = inp[:, -(args.max_seq_len - args.max_new_tokens) :]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = runner.generate(
                inp,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                speculative=args.speculative,
                max_draft_tokens=args.max_draft_tokens,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            toks = out.get("token_ids", [])
            n_tok = len(toks)
            prefill_s = float(out.get("prefill_sec", 0.0))
            dec_s = max(dt - prefill_s, 1e-6)
            text = tok.decode(toks, skip_special_tokens=True) if n_tok else ""
            messages.append({"role": "assistant", "content": text})

            cat_tokens[cat] += n_tok
            cat_time[cat] += dt
            cat_dec_time[cat] += dec_s
            total_tokens += n_tok
            total_time += dt
            total_decode_time += dec_s
            turn_count += 1

            spec_stats = out.get("speculative_stats") or {}
            if "total_accepted" in spec_stats and "rounds" in spec_stats:
                total_accepted += int(spec_stats["total_accepted"])
                total_rounds += int(spec_stats["rounds"])

        if (q_idx + 1) % 10 == 0 or (q_idx + 1) == len(questions):
            cur_tps = total_tokens / max(total_time, 1e-6)
            cur_dec_tps = total_tokens / max(total_decode_time, 1e-6)
            print(
                f"[{q_idx + 1}/{len(questions)}] turns={turn_count} tokens={total_tokens} "
                f"decode={cur_dec_tps:.2f} tok/s | e2e={cur_tps:.2f} tok/s",
                flush=True,
            )

    per_category = {
        cat: {
            "tokens": cat_tokens[cat],
            "seconds": round(cat_time[cat], 3),
            "decode_tok_s": round(cat_tokens[cat] / max(cat_dec_time[cat], 1e-6), 2),
            "tok_s": round(cat_tokens[cat] / max(cat_time[cat], 1e-6), 2),
        }
        for cat in sorted(cat_tokens)
    }
    return {
        "mode": "direct",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": args.model,
        "draft_model": args.draft_model,
        "speculative": args.speculative,
        "max_draft_tokens": args.max_draft_tokens,
        "first_turn_only": args.first_turn_only,
        "kv_mode": args.kv_mode,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "load_s": round(load_s, 2),
        "questions": len(questions),
        "turns": turn_count,
        "total_tokens": total_tokens,
        "total_seconds": round(total_time, 3),
        "decode_tok_s": round(total_tokens / max(total_decode_time, 1e-6), 2),
        "overall_tok_s": round(total_tokens / max(total_time, 1e-6), 2),
        "mean_accepted_per_round": round(total_accepted / max(total_rounds, 1), 3) if total_rounds else None,
        "per_category": per_category,
    }


def run_http(args: argparse.Namespace, questions: list[dict]) -> dict:
    base = args.base_url.rstrip("/")
    url = f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    cat_tokens: dict[str, int] = defaultdict(int)
    cat_time: dict[str, float] = defaultdict(float)
    total_tokens = 0
    total_time = 0.0
    turn_count = 0

    for q_idx, item in enumerate(questions):
        cat = str(item.get("category", "unknown"))
        messages: list[dict] = []
        raw_turns = list(item.get("turns", []))
        turns_iter = raw_turns[:1] if args.first_turn_only else raw_turns
        for turn_text in turns_iter:
            messages.append({"role": "user", "content": str(turn_text)})
            payload = {
                "model": args.model,
                "messages": messages,
                "max_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "chat_template_kwargs": {"enable_thinking": args.enable_thinking},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0

            choice = (body.get("choices") or [{}])[0]
            content = ((choice.get("message") or {}).get("content")) or ""
            usage = body.get("usage") or {}
            timings = body.get("timings") or {}
            n_tok = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
            decode_s = float(timings["predicted_ms"]) / 1000.0 if "predicted_ms" in timings else dt

            messages.append({"role": "assistant", "content": content})
            cat_tokens[cat] += n_tok
            cat_time[cat] += decode_s
            total_tokens += n_tok
            total_time += decode_s
            turn_count += 1

        if (q_idx + 1) % 10 == 0 or (q_idx + 1) == len(questions):
            cur_tps = total_tokens / max(total_time, 1e-6)
            print(
                f"[{q_idx + 1}/{len(questions)}] turns={turn_count} tokens={total_tokens} avg={cur_tps:.2f} tok/s",
                flush=True,
            )

    per_category = {
        cat: {
            "tokens": cat_tokens[cat],
            "seconds": round(cat_time[cat], 3),
            "tok_s": round(cat_tokens[cat] / max(cat_time[cat], 1e-6), 2),
        }
        for cat in sorted(cat_tokens)
    }
    return {
        "mode": "http",
        "base_url": args.base_url,
        "model": args.model,
        "first_turn_only": args.first_turn_only,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "questions": len(questions),
        "turns": turn_count,
        "total_tokens": total_tokens,
        "total_seconds": round(total_time, 3),
        "overall_tok_s": round(total_tokens / max(total_time, 1e-6), 2),
        "per_category": per_category,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Spec-Bench benchmark harness for MATE")
    parser.add_argument("--model", required=True, help="HF repo id or local checkpoint path")
    parser.add_argument("--draft-model", default=None, help="Optional HF draft model (e.g. z-lab/Qwen3.8-27B-DFlash2)")
    parser.add_argument("--speculative", default="auto", choices=["none", "auto", "native_mtp"])
    parser.add_argument("--max-draft-tokens", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--kv-mode", default="r4kv", choices=["r4kv", "bf16"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    parser.add_argument("--first-turn-only", action="store_true", default=False, help="Evaluate first turn per question only (matches 480-turn Spec-Bench leaderboard protocol)")
    parser.add_argument("--no-cuda-graph", action="store_true", default=False)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base-url", default=None, help="Benchmark an OpenAI-compatible HTTP server instead of direct runner")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--dataset", default=None, help="Optional local path to Spec-Bench question.jsonl")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()
    if args.max_draft_tokens is None and args.draft_model is None and args.speculative == "native_mtp":
        args.max_draft_tokens = 3

    questions = load_spec_bench_questions(
        dataset_path=args.dataset,
        categories=args.categories,
        max_questions=args.max_questions,
    )
    print(f"[spec-bench] Loaded {len(questions)} questions", flush=True)

    summary = run_http(args, questions) if args.base_url else run_direct(args, questions)
    print(json.dumps(summary, indent=2), flush=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
