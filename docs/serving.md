# Serving and CLI Guide

MATE exposes a headless HTTP server and CLI without a web UI. The same engine serves OpenAI-compatible endpoints, Anthropic Messages endpoints (for Claude Code and agentic harnesses), interactive terminal chat, and offline hardware fit planning.

## Hardware Auto-Fit (`mate fit` and `mate run`)

`mate fit` computes an offline memory budget (weights, KV cache, activations, free margin, and 3-tier offload split when needed) without downloading model weights:

```bash
mate fit Qwen/Qwen3.8-27B
mate fit inkling-2-mini --ctx 32768 --vram-gb 24 --ram-gb 64
mate fit qwen3.8-flash-next --vram-gb 24 --ram-gb 64 --json
```

`mate run` resolves the same auto-fit plan and launches interactive chat, a one-shot prompt, or the HTTP server:

```bash
mate run Qwen/Qwen3.8-27B --dry-run
mate run Qwen/Qwen3.8-27B --prompt "Write a C++20 lock-free ring buffer."
mate run Qwen/Qwen3.8-27B --serve --host 127.0.0.1 --port 8000
```

Flags common to `mate fit` and `mate run`:

- `--ctx <N>`: target context length in tokens (default `8192`).
- `--vram-gb <GB>`: override detected GPU VRAM (`0` forces CPU-only planning).
- `--ram-gb <GB>`: override detected host RAM.
- `--compute-cap <sm_XX>`: override GPU compute capability (for example `sm_89`, `sm_120a`).
- `--prefer-quality`: bias bitwidth and KV precision toward quality over VRAM margin.

## HTTP Server (`mate serve`)

Start the server with explicit backend, KV cache, and speculative decoding controls:

```bash
mate serve Qwen/Qwen3.8-27B \
  --host 127.0.0.1 \
  --port 8000 \
  --bits 3 \
  --backend auto \
  --kv-backend r4kv \
  --speculative auto
```

### Supported Routes

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and loaded model status |
| `GET` | `/metrics` | Prometheus-style counters and latency metrics |
| `GET` | `/v1/stats` | JSON engine telemetry (KV compression, spec acceptance, cache hits) |
| `GET` | `/v1/models` | Loaded model metadata |
| `POST` | `/v1/completions` | OpenAI text completions (streaming and non-streaming) |
| `POST` | `/v1/chat/completions` | OpenAI chat completions with optional `reasoning_content` and `tool_calls` |
| `POST` | `/v1/messages` | Anthropic Messages API (streaming SSE and non-streaming JSON) |
| `POST` | `/v1/messages/count_tokens` | Exact token count without executing a forward pass |

## Anthropic `/v1/messages` and Claude Code

MATE implements `/v1/messages` directly in `mate/anthropic_api.py` on top of `MateEngine`. Point Claude Code or the Anthropic SDK at the local server:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_API_KEY=local-mate
```

Supported Anthropic protocol features:

- System prompts (string or content-block array), multi-turn messages, `tools` / `tool_choice`, `tool_use` and `tool_result` blocks, and `thinking` blocks.
- Standard SSE event sequence: `message_start`, `content_block_start`, `content_block_delta` (`thinking_delta`, `text_delta`, `input_json_delta`), `content_block_stop`, `message_delta`, `message_stop`.
- Automatic AgSpec suffix indexing of `tool_result` text (file reads, test output, grep matches, diffs) so verbatim spans in follow-up agent edits draft cleanly at zero extra model cost.

## Streaming Think and Tool-Call Parser

`mate/stream_parser.py` implements an incremental finite-state parser (`StreamTagParser`) that separates reasoning and tool calls across arbitrary sub-token chunk boundaries:

- Thinking tags: `<think>...</think>`, `<thought>...</thought>`, and `<|thought|>...<|/thought|>`.
- Tool call formats: Qwen XML (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`), Qwen3 parameter blocks (`<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`), and Llama JSON (`{"name": ..., "parameters": ...}`).
- Unclosed tags or trailing buffered text flush cleanly on `finish()` without silently dropping tokens.

On `/v1/chat/completions`, reasoning and tool calls are returned via standard `reasoning_content` and `tool_calls` fields; on `/v1/messages`, they map to `thinking` and `tool_use` content blocks.

## Checkpoint Quantization (`mate quantize`)

Quantize Hugging Face, GGUF, EXL3, MLX, FP8, NVFP4, MXFP4, AWQ, GPTQ, or bnb-NF4 checkpoints to CPTC-TQIR `.safetensors`:

```bash
mate quantize Qwen/Qwen3.8-27B -o qwen38-27b-cptc3.safetensors --bits 3
mate quantize nvidia/Qwen3.8-Flash-Next-NVFP4 -o flash-next.safetensors --bits 4 --routed-bits 2
```

By default, vision/audio towers and pretrained MTP/drafter tensors stay in BF16/FP16 (`--quantize-towers` opts into tower quantization; `--drop-mtp` omits MTP tensors on export).

## Speculative Decoding Controls

`--speculative` accepts:

- `auto` (default): selects the bundled pretrained drafter when present (such as `mtp.safetensors` for Inkling-2-Mini or DFlash-2 for Qwen3.8), falling back to the adaptive Mojo suffix + neural router.
- `router`: enables the full adaptive verifier router across suffix, neural drafter, and M=1 fallback.
- `suffix`: lossless prompt/tool-output suffix matching only (zero extra VRAM).
- `none`: plain autoregressive decode.

All speculative modes preserve exact greedy (`T=0.0`) and exact target-distribution (`T>0.0` rejection / Joint Block Verification) semantics.
