"""End-to-end and unit tests for v2-M2 Wave 1 C++20 runtime integration."""

from __future__ import annotations

import json
import signal
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "mate" / "csrc" / "runtime"
MATE_SERVE_CPP = RUNTIME_DIR / "mate_serve.cpp"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    url: str,
    payload: dict | None = None,
    method: str | None = None,
) -> tuple[int, dict, dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_method = method or ("POST" if data is not None else "GET")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=req_method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, json.loads(body), hdrs
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8")
        hdrs = {k.lower(): v for k, v in err.headers.items()}
        return err.code, json.loads(body), hdrs


def _http_sse(url: str, payload: dict) -> tuple[int, list[tuple[str | None, str]], dict[str, str]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events: list[tuple[str | None, str]] = []
    with urllib.request.urlopen(req, timeout=10) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        raw = resp.read().decode("utf-8")
        cur_event: str | None = None
        for line in raw.splitlines():
            if line.startswith("event:"):
                cur_event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                events.append((cur_event, line[len("data:") :].strip()))
                cur_event = None
        return resp.status, events, hdrs


def _write_aligned_safetensors(
    out_path: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str],
) -> None:
    """Write a safetensors file whose data section and every tensor start at 64B alignment."""
    dtype_map = {
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.uint8: "U8",
        torch.int32: "I32",
    }
    header: dict[str, object] = {"__metadata__": dict(metadata)}
    blobs: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        t = tensor.detach().contiguous().cpu()
        raw = t.view(torch.uint8).numpy().tobytes()
        # Pad between tensors if needed so every tensor offset is a multiple of 64 bytes.
        pad = (-offset) % 64
        if pad:
            blobs.append(b"\x00" * pad)
            offset += pad
        start = offset
        end = start + len(raw)
        header[name] = {
            "dtype": dtype_map[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [start, end],
        }
        blobs.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with trailing spaces so (8 + len(header_bytes)) % 64 == 0.
    hdr_pad = (-(8 + len(header_bytes))) % 64
    if hdr_pad:
        header_bytes += b" " * hdr_pad

    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for blob in blobs:
            f.write(blob)


def _build_tiny_tokenizer(vocab_size: int) -> Tokenizer:
    """Build a small ByteLevel BPE tokenizer with deterministic token IDs."""
    base_tokens = [
        "<pad>",
        "<bos>",
        "<eos>",
        "<|im_start|>",
        "<|im_end|>",
        "Hello",
        " world",
        " from",
        " mate",
        " v2",
        " runtime",
        "!",
        "\n",
        "user",
        "assistant",
        "system",
    ]
    # Include byte-level printable ASCII characters used by ByteLevel pre-tokenizer.
    vocab: dict[str, int] = {}
    for tok in base_tokens:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    # Fill remaining slots with single-char tokens so ByteLevel BPE encodes cleanly.
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 :.,?-"
    for ch in alphabet:
        if len(vocab) >= vocab_size:
            break
        key = "\u0120" if ch == " " else ch
        if key not in vocab:
            vocab[key] = len(vocab)
    while len(vocab) < vocab_size:
        vocab[f"tok_{len(vocab)}"] = len(vocab)

    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<pad>", "<bos>", "<eos>", "<|im_start|>", "<|im_end|>"])
    return tok


def _create_tiny_v2_model_dir(model_dir: Path) -> dict[str, object]:
    """Create a self-contained tiny .mate.safetensors v2 model directory."""
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = 64
    hidden_size = 16
    intermediate_size = 32
    num_heads = 2
    num_kv_heads = 1
    head_dim = 8

    config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": 1,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "quantization_config": {
            "quant_method": "mate",
            "bits": 4,
            "group_size": 16,
            "lm_head_bits": 6,
            "format_version": 2,
            "folded_hadamard": True,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    tok = _build_tiny_tokenizer(vocab_size)
    tok.save(str(model_dir / "tokenizer.json"))

    chat_template = (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    (model_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<bos>", "eos_token": "<eos>"}),
        encoding="utf-8",
    )

    gen = torch.Generator().manual_seed(42)
    embed = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.float32) * 0.25
    # Bias lm_head rows 5..11 ("Hello", " world", " from", " mate", " v2", " runtime", "!")
    # so greedy decode emits readable tokens from the tokenizer vocab.
    lm_head = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.float32) * 0.05
    lm_head[5] = 2.0
    lm_head[6] = 1.8

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": embed,
        "model.layers.0.input_layernorm.weight": torch.ones((hidden_size,), dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((hidden_size, hidden_size), generator=gen, dtype=torch.float32) * 0.1,
        "model.layers.0.self_attn.k_proj.weight": torch.randn((num_kv_heads * head_dim, hidden_size), generator=gen, dtype=torch.float32) * 0.1,
        "model.layers.0.self_attn.v_proj.weight": torch.randn((num_kv_heads * head_dim, hidden_size), generator=gen, dtype=torch.float32) * 0.1,
        "model.layers.0.self_attn.o_proj.weight": torch.randn((hidden_size, hidden_size), generator=gen, dtype=torch.float32) * 0.1,
        "model.layers.0.self_attn.q_proj.svh": torch.ones((hidden_size,), dtype=torch.float32),
        "model.layers.0.post_attention_layernorm.weight": torch.ones((hidden_size,), dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": torch.randn((intermediate_size, hidden_size), generator=gen, dtype=torch.float32) * 0.1,
        "model.layers.0.mlp.up_proj.weight": torch.randn((intermediate_size, hidden_size), generator=gen, dtype=torch.float32) * 0.1,
        "model.layers.0.mlp.down_proj.weight": torch.randn((hidden_size, intermediate_size), generator=gen, dtype=torch.float32) * 0.1,
        "model.norm.weight": torch.ones((hidden_size,), dtype=torch.float32),
        "lm_head.weight": lm_head,
    }

    layers_meta = {
        "model.layers.0.self_attn.q_proj": {
            "out_features": hidden_size,
            "in_features": hidden_size,
            "bits": 4,
            "has_svh": True,
        }
    }
    metadata = {
        "format": "mate-trellis-v2",
        "folded_hadamard": json.dumps({"r1": True, "r2": True}),
        "layers": json.dumps(layers_meta),
    }
    _write_aligned_safetensors(model_dir / "model.mate.safetensors", tensors, metadata)
    return {"config": config, "model_dir": model_dir}


@pytest.fixture(scope="module")
def wave1_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    out_dir = tmp_path_factory.mktemp("mate_wave1_integration")
    serve_bin = out_dir / "mate-serve"

    cmd_bin = [
        "g++",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        str(MATE_SERVE_CPP),
        "-o",
        str(serve_bin),
    ]
    res_bin = subprocess.run(cmd_bin, capture_output=True, text=True, check=False)
    assert res_bin.returncode == 0, f"mate-serve build failed:\n{res_bin.stderr}"
    assert res_bin.stderr.strip() == "", f"unexpected compiler warnings:\n{res_bin.stderr}"

    model_dir = out_dir / "tiny-qwen3-v2"
    _create_tiny_v2_model_dir(model_dir)
    return {"serve_bin": serve_bin, "model_dir": model_dir, "out_dir": out_dir}


def test_wave1_config_loader_and_backend_unit(wave1_env: dict[str, Path]) -> None:
    """Verify ModelConfig arch detection, 64B-aligned v2 checkpoint staging, and Wave1Backend."""
    out_dir = wave1_env["out_dir"]
    model_dir = wave1_env["model_dir"]

    # Write sample HF configs for HybridGdn, Gemma4, and LoopedMoe detection.
    cfg_gdn = out_dir / "cfg_gdn.json"
    cfg_gdn.write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForCausalLM"],
                "vocab_size": 151936,
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "num_attention_heads": 40,
                "num_key_value_heads": 8,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "full_attention_interval": 4,
            }
        ),
        encoding="utf-8",
    )
    cfg_gemma4 = out_dir / "cfg_gemma4.json"
    cfg_gemma4.write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": {
                    "model_type": "gemma4_text",
                    "vocab_size": 262144,
                    "hidden_size": 3840,
                    "num_hidden_layers": 48,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 256,
                    "global_head_dim": 512,
                    "sliding_window": 1024,
                    "attention_k_eq_v": True,
                    "use_layer_scalar": True,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg_inkling = out_dir / "cfg_inkling.json"
    cfg_inkling.write_text(
        json.dumps(
            {
                "model_type": "inkling2",
                "architectures": ["Inkling2ForCausalLM"],
                "vocab_size": 65536,
                "hidden_size": 2048,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "num_local_experts": 64,
                "num_experts_per_tok": 8,
                "num_recurrent_steps": 2,
                "eos_token_id": [2, 151645],
            }
        ),
        encoding="utf-8",
    )

    harness_cpp = out_dir / "test_wave1_unit.cpp"
    harness_bin = out_dir / "test_wave1_unit"
    harness_cpp.write_text(
        r"""
#include "wave1_runners.hpp"

#include <cassert>
#include <iostream>
#include <string>

using namespace mate::runtime;

int main(int argc, char** argv) {
    assert(argc == 5);
    const std::string model_dir = argv[1];
    const std::string gdn_path = argv[2];
    const std::string gemma4_path = argv[3];
    const std::string inkling_path = argv[4];

    // 1. ModelConfig auto-detection across all 4 Wave 1 architectures.
    const ModelConfig q3 = ModelConfig::from_hf_config_json(model_dir);
    assert(q3.arch == ArchKind::DenseGqa);
    assert(q3.quant.enabled);
    assert(q3.quant.bits == 4);
    assert(q3.quant.lm_head_bits == 6);
    assert(q3.quant.has_folded_hadamard);

    const ModelConfig gdn = ModelConfig::from_hf_config_json(gdn_path);
    assert(gdn.arch == ArchKind::HybridGdn);
    assert(gdn.linear_num_key_heads == 16);
    assert(gdn.full_attention_interval == 4);

    const ModelConfig g4 = ModelConfig::from_hf_config_json(gemma4_path);
    assert(g4.arch == ArchKind::Gemma4);
    assert(g4.attention_k_eq_v);
    assert(g4.has_layer_scalar);
    assert(g4.global_head_dim == 512);
    assert(g4.sliding_window == 1024);

    const ModelConfig ink = ModelConfig::from_hf_config_json(inkling_path);
    assert(ink.arch == ArchKind::LoopedMoe);
    assert(ink.num_experts == 64);
    assert(ink.num_experts_per_tok == 8);
    assert(ink.num_recurrent_steps == 2);
    assert(ink.is_eos(2));
    assert(ink.is_eos(151645));

    // 2. Wave1Backend loads 64B-aligned v2 checkpoint, tokenizer, and Jinja template.
    Wave1BackendOptions opts;
    opts.model_dir = model_dir;
    opts.max_kv_pages = 32;
    opts.page_size = 16;
    opts.require_64b_aligned = true;

    Wave1Backend backend(opts);
    assert(backend.loader().num_shards() == 1);
    assert(backend.loader().all_tensors_64b_aligned());
    assert(backend.loader().format_version() == 2);
    assert(backend.loader().has_folded_hadamard());
    assert(backend.loader().svh_layer_count() >= 1);
    assert(backend.loader().total_staged_bytes() > 0);
    assert(backend.weight_arena().used() >= backend.loader().total_staged_bytes());
    assert(backend.has_tokenizer());
    assert(backend.has_chat_template());

    // Verify Jinja chat template rendering and tokenization.
    const std::string rendered = backend.render_chat_messages({{"user", "Hello"}}, true);
    assert(rendered.find("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n") != std::string::npos);

    // Run 3 steps through BatchScheduler and confirm CudaGraphRunner capture + replay.
    SchedulerConfig scfg;
    scfg.max_batch_size = 4;
    scfg.max_kv_pages = 32;
    scfg.page_size = 16;
    BatchScheduler sched(scfg);

    RequestState req;
    req.prompt_tokens = backend.tokenize("user: Hello\n");
    assert(!req.prompt_tokens.empty());
    req.max_tokens = 3;
    req.temperature = 0.0f;
    req.eos_token_id = backend.eos_token_id();
    const uint64_t rid = sched.enqueue(req);

    assert(sched.step_once(backend) == 1);
    assert(sched.step_once(backend) == 1);
    assert(sched.step_once(backend) == 1);
    assert(backend.graph_runner().capture_count() == 1);
    assert(backend.graph_runner().replay_count() == 2);

    RequestState done;
    assert(sched.get_request(rid, done));
    assert(done.status == RequestStatus::Finished);
    assert(done.generated_tokens.size() == 3);
    // KV pages released back to backend pool upon finish.
    assert(backend.kv_pool().used_count() == 0);

    std::cout << "WAVE1_UNIT_OK\n";
    return 0;
}
""",
        encoding="utf-8",
    )

    res_compile = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-I{RUNTIME_DIR}",
            str(harness_cpp),
            "-o",
            str(harness_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_compile.returncode == 0, f"wave1 unit compile failed:\n{res_compile.stderr}"
    assert res_compile.stderr.strip() == "", f"unexpected compiler warnings:\n{res_compile.stderr}"

    res_run = subprocess.run(
        [str(harness_bin), str(model_dir), str(cfg_gdn), str(cfg_gemma4), str(cfg_inkling)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_run.returncode == 0, f"wave1 unit run failed:\n{res_run.stderr}"
    assert res_run.stdout.strip() == "WAVE1_UNIT_OK"


@pytest.fixture(scope="module")
def running_wave1_server(wave1_env: dict[str, Path]):
    port = _find_free_port()
    model_dir = wave1_env["model_dir"]
    proc = subprocess.Popen(
        [
            str(wave1_env["serve_bin"]),
            "--model",
            str(model_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-batch",
            "8",
            "--max-kv-pages",
            "64",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            pytest.fail(f"mate-serve exited early ({proc.returncode}): {out}\n{err}")
        try:
            status, body, _ = _http_json(f"{base_url}/health")
            if status == 200 and body.get("status") == "ok":
                ready = True
                break
        except Exception:
            time.sleep(0.05)

    assert ready, "mate-serve with Wave1Backend did not become healthy in time"
    yield {"base_url": base_url, "model_name": model_dir.name, "proc": proc}

    proc.send_signal(signal.SIGTERM)
    try:
        rc = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)
        pytest.fail("mate-serve did not exit cleanly on SIGTERM")
    assert rc == 0, f"mate-serve exited with non-zero code on SIGTERM: {rc}"


def test_wave1_models_endpoint(running_wave1_server: dict) -> None:
    base = running_wave1_server["base_url"]
    model_name = running_wave1_server["model_name"]

    status, models_resp, _ = _http_json(f"{base}/v1/models")
    assert status == 200
    assert models_resp["object"] == "list"
    assert len(models_resp["data"]) == 1
    assert models_resp["data"][0]["id"] == model_name
    assert models_resp["data"][0]["owned_by"] == "mate"


def test_wave1_chat_completions_non_streaming_and_streaming(running_wave1_server: dict) -> None:
    base = running_wave1_server["base_url"]
    model_name = running_wave1_server["model_name"]

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ],
        "max_tokens": 5,
        "temperature": 0.0,
        "stream": False,
    }
    status, resp, _ = _http_json(f"{base}/v1/chat/completions", payload)
    assert status == 200
    assert resp["object"] == "chat.completion"
    assert resp["model"] == model_name
    content = resp["choices"][0]["message"]["content"]
    assert isinstance(content, str) and len(content) > 0
    assert resp["usage"]["prompt_tokens"] > 0
    assert resp["usage"]["completion_tokens"] == 5

    # Streaming SSE must emit matching text and terminate with [DONE].
    stream_payload = dict(payload, stream=True)
    status_s, events, hdrs = _http_sse(f"{base}/v1/chat/completions", stream_payload)
    assert status_s == 200
    assert "text/event-stream" in hdrs.get("content-type", "")
    assert events[-1][1] == "[DONE]"
    chunks = [json.loads(data) for _, data in events[:-1]]
    streamed_text = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c.get("choices")
    )
    assert streamed_text == content


def test_wave1_anthropic_messages_non_streaming_and_streaming(running_wave1_server: dict) -> None:
    base = running_wave1_server["base_url"]
    model_name = running_wave1_server["model_name"]

    payload = {
        "model": model_name,
        "system": "Be brief.",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 5,
        "temperature": 0.0,
        "stream": False,
    }
    status, resp, _ = _http_json(f"{base}/v1/messages", payload)
    assert status == 200
    assert resp["type"] == "message"
    assert resp["role"] == "assistant"
    assert resp["model"] == model_name
    assert resp["content"][0]["type"] == "text"
    text = resp["content"][0]["text"]
    assert isinstance(text, str) and len(text) > 0
    assert resp["usage"]["input_tokens"] > 0
    assert resp["usage"]["output_tokens"] == 5

    stream_payload = dict(payload, stream=True)
    status_s, events, hdrs = _http_sse(f"{base}/v1/messages", stream_payload)
    assert status_s == 200
    assert "text/event-stream" in hdrs.get("content-type", "")
    event_names = [ev for ev, _ in events]
    assert "message_start" in event_names
    assert "content_block_delta" in event_names
    assert event_names[-1] == "message_stop"
    streamed_text = "".join(
        json.loads(data)["delta"]["text"]
        for ev, data in events
        if ev == "content_block_delta"
    )
    assert streamed_text == text
