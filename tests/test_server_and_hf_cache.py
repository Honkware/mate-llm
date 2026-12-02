from __future__ import annotations

import json
import threading
from types import SimpleNamespace
import urllib.error
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.hf_cache import IsoQuantHFCache, generate_with_isoquant
from mate.server import MateEngine, create_server


class _TinyVocabTokenizer:
    """Minimal deterministic word-level tokenizer for server and engine tests."""

    def __init__(self, use_template: bool = True) -> None:
        self._words = ["<pad>", "<bos>", "<eos>", "hello", "world", "from", "mate", "kv", "cache"]
        self._w2i = {w: i for i, w in enumerate(self._words)}
        self.eos_token_id = 2
        self._use_template = use_template

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        if not self._use_template:
            raise ValueError("chat_template is not set")
        lines = [f"<|{m['role']}|>{m['content']}" for m in messages]
        if add_generation_prompt:
            lines.append("<|assistant|>")
        return "\n".join(lines)

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        toks = [1] + [self._w2i.get(tok, 3) for tok in text.lower().split()]
        ids = torch.tensor([toks], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.tolist()
        else:
            ids = list(token_ids)
        words = []
        for idx in ids:
            w = self._words[int(idx) % len(self._words)]
            if skip_special_tokens and w in ("<pad>", "<bos>", "<eos>"):
                continue
            words.append(w)
        return " ".join(words)


class _DeterministicKVModel(nn.Module):
    """Lightweight causal LM stub that exercises IsoQuantHFCache across 4 layers."""

    def __init__(self, output_token_ids: list[int], vocab_size: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.output_token_ids = list(output_token_ids)
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.n_kv_heads = 4
        self.head_dim = 64

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        cache=None,
        use_cache: bool = True,
    ) -> SimpleNamespace:
        kv = cache if cache is not None else past_key_values
        b_sz, seq_len = input_ids.shape
        seen_before = kv.get_seq_length(0) if kv is not None else 0

        if kv is not None and use_cache:
            gen = torch.Generator().manual_seed(seen_before + 17)
            for layer_idx in range(self.num_layers):
                k = torch.randn(b_sz, self.n_kv_heads, seq_len, self.head_dim, generator=gen)
                v = torch.randn(b_sz, self.n_kv_heads, seq_len, self.head_dim, generator=gen)
                kv.update(k, v, layer_idx=layer_idx)

        step_idx = 0 if seq_len > 1 else max(0, seen_before - self._last_prompt_len + 1)
        if seq_len > 1:
            self._last_prompt_len = seq_len

        next_tok = (
            self.output_token_ids[step_idx]
            if step_idx < len(self.output_token_ids)
            else 2
        )
        logits = torch.full((b_sz, seq_len, self.vocab_size), -10.0)
        logits[:, -1, next_tok] = 10.0
        return SimpleNamespace(logits=logits, past_key_values=kv)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_sse(url: str, payload: dict) -> tuple[int, str, list[str]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read().decode("utf-8")
        events: list[str] = []
        for block in raw.split("\n\n"):
            line = block.strip()
            if line.startswith("data: "):
                events.append(line[len("data: ") :])
        return resp.status, ctype, events


def test_isoquant_hf_cache_multilayer_gqa_prefill_and_decode():
    torch.manual_seed(7)
    num_layers = 4
    b_sz, n_kv_heads, prefill_len, head_dim = 2, 4, 16, 64

    cache = IsoQuantHFCache(max_seq_len=128, seed=3)
    assert len(cache) == 0
    assert cache.get_seq_length() == 0
    assert cache.get_max_cache_shape() == 128
    assert cache.get_mask_sizes(prefill_len, layer_idx=0) == (prefill_len, 0)
    assert cache.get_mask_sizes(torch.arange(prefill_len), layer_idx=0) == (prefill_len, 0)

    prefill_k = [torch.randn(b_sz, n_kv_heads, prefill_len, head_dim) for _ in range(num_layers)]
    prefill_v = [torch.randn(b_sz, n_kv_heads, prefill_len, head_dim) for _ in range(num_layers)]

    for layer_idx in range(num_layers):
        rk, rv = cache.update(prefill_k[layer_idx], prefill_v[layer_idx], layer_idx=layer_idx)
        assert rk.shape == (b_sz, n_kv_heads, prefill_len, head_dim)
        assert rv.shape == (b_sz, n_kv_heads, prefill_len, head_dim)
        assert rk.dtype == prefill_k[layer_idx].dtype

    assert len(cache) == num_layers
    for layer_idx in range(num_layers):
        assert cache.get_seq_length(layer_idx) == prefill_len
        assert cache.get_mask_sizes(1, layer_idx=layer_idx) == (prefill_len + 1, 0)

    # Single-token decode step across all layers.
    for layer_idx in range(num_layers):
        k_dec = torch.randn(b_sz, n_kv_heads, 1, head_dim)
        v_dec = torch.randn(b_sz, n_kv_heads, 1, head_dim)
        rk, rv = cache.update(k_dec, v_dec, layer_idx=layer_idx)

        expected_k = torch.cat([prefill_k[layer_idx], k_dec], dim=2)
        expected_v = torch.cat([prefill_v[layer_idx], v_dec], dim=2)
        assert rk.shape == expected_k.shape
        assert rv.shape == expected_v.shape

        cos_k = float(F.cosine_similarity(rk, expected_k, dim=-1).mean().item())
        cos_v = float(F.cosine_similarity(rv, expected_v, dim=-1).mean().item())
        assert cos_k > 0.96, f"layer {layer_idx} key cosine {cos_k:.4f} <= 0.96"
        assert cos_v > 0.96, f"layer {layer_idx} value cosine {cos_v:.4f} <= 0.96"

    stats = cache.memory_stats()
    assert stats["num_layers"] == num_layers
    assert stats["seq_len"] == prefill_len + 1
    assert stats["fp16_bytes"] > stats["compressed_bytes"] > 0
    assert stats["compression_ratio"] > 4.0, f"expected >4x compression, got {stats['compression_ratio']:.2f}x"


def test_isoquant_hf_cache_crop_batch_select_and_reset():
    torch.manual_seed(19)
    cache = IsoQuantHFCache(max_seq_len=64, seed=1)
    k = torch.randn(2, 4, 12, 64)
    v = torch.randn(2, 4, 12, 64)
    cache.update(k, v, layer_idx=0)
    assert cache.get_seq_length(0) == 12

    cache.crop(8)
    assert cache.get_seq_length(0) == 8
    cache.crop(-2)
    assert cache.get_seq_length(0) == 6

    cache.batch_select_indices(torch.tensor([1]))
    assert cache.batch_size == 1
    rk, rv = cache.update(torch.empty(1, 4, 0, 64), torch.empty(1, 4, 0, 64), layer_idx=0)
    assert rk.shape == (1, 4, 6, 64)
    assert float(F.cosine_similarity(rk, k[1:2, :, :6, :], dim=-1).mean().item()) > 0.96
    assert float(F.cosine_similarity(rv, v[1:2, :, :6, :], dim=-1).mean().item()) > 0.96

    cache.reset()
    assert len(cache) == 0
    assert cache.get_seq_length(0) == 0
    assert cache.memory_stats()["seq_len"] == 0


def test_generate_with_isoquant_on_tiny_hf_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(5)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg).eval()
    tok = _TinyVocabTokenizer()

    result = generate_with_isoquant(model, tok, "hello mate", max_new_tokens=5, max_seq_len=64)
    assert result["prompt_tokens"] == 3
    assert result["completion_tokens"] == 5
    assert result["tokens_per_sec"] > 0.0
    assert isinstance(result["text"], str)
    assert result["kv_stats"]["num_layers"] == 2
    assert result["kv_stats"]["seq_len"] >= 7


def test_openai_server_endpoints_and_sse_streaming():
    # Tokens: "hello", "from", "mate", "kv", "cache", <eos>
    model = _DeterministicKVModel(output_token_ids=[3, 5, 6, 7, 8, 2])
    tokenizer = _TinyVocabTokenizer(use_template=True)
    engine = MateEngine(model=model, tokenizer=tokenizer, model_name="mate-test-3b", use_isoquant_kv=True)

    server = create_server(engine, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # GET /health
        status, health = _http_json(f"{base_url}/health")
        assert status == 200
        assert health["status"] == "ok"
        assert health["model"] == "mate-test-3b"
        assert health["backend"] == "mate"

        # GET /v1/models
        status, models = _http_json(f"{base_url}/v1/models")
        assert status == 200
        assert models["object"] == "list"
        assert len(models["data"]) == 1
        assert models["data"][0]["id"] == "mate-test-3b"
        assert models["data"][0]["owned_by"] == "mate"

        # POST /v1/chat/completions (non-streaming)
        chat_payload = {
            "model": "mate-test-3b",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        }
        status, chat_resp = _http_json(f"{base_url}/v1/chat/completions", method="POST", payload=chat_payload)
        assert status == 200
        assert chat_resp["object"] == "chat.completion"
        assert chat_resp["choices"][0]["message"]["role"] == "assistant"
        assert chat_resp["choices"][0]["message"]["content"] == "hello from mate kv cache"
        assert chat_resp["choices"][0]["finish_reason"] == "stop"
        assert chat_resp["usage"]["completion_tokens"] == 5
        assert chat_resp["usage"]["total_tokens"] == chat_resp["usage"]["prompt_tokens"] + 5
        assert chat_resp["mate_stats"]["tok_per_sec"] > 0.0
        assert chat_resp["mate_stats"]["kv_compression_ratio"] > 0.0

        # POST /v1/chat/completions (streaming SSE)
        stream_payload = dict(chat_payload, stream=True)
        status, ctype, events = _http_sse(f"{base_url}/v1/chat/completions", stream_payload)
        assert status == 200
        assert "text/event-stream" in ctype
        assert events[-1] == "[DONE]"
        chunks = [json.loads(ev) for ev in events[:-1]]
        assert len(chunks) >= 2
        assert chunks[0]["object"] == "chat.completion.chunk"
        assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
        assembled = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert assembled == "hello from mate kv cache"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["mate_stats"]["tok_per_sec"] > 0.0

        # POST /v1/completions (non-streaming)
        cmpl_payload = {
            "model": "mate-test-3b",
            "prompt": "hello world",
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        }
        status, cmpl_resp = _http_json(f"{base_url}/v1/completions", method="POST", payload=cmpl_payload)
        assert status == 200
        assert cmpl_resp["object"] == "text_completion"
        assert cmpl_resp["choices"][0]["text"] == "hello from mate kv cache"
        assert cmpl_resp["choices"][0]["finish_reason"] == "stop"
        assert cmpl_resp["mate_stats"]["kv_compression_ratio"] > 0.0

        # POST /v1/completions (streaming SSE)
        status, ctype, events = _http_sse(f"{base_url}/v1/completions", dict(cmpl_payload, stream=True))
        assert status == 200
        assert "text/event-stream" in ctype
        assert events[-1] == "[DONE]"
        cmpl_chunks = [json.loads(ev) for ev in events[:-1]]
        assert "".join(c["choices"][0]["text"] for c in cmpl_chunks) == "hello from mate kv cache"
        assert cmpl_chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # 404 and 400 checks
        status, err_404 = _http_json(f"{base_url}/v1/unknown")
        assert status == 404
        assert "error" in err_404
        status, err_400 = _http_json(f"{base_url}/v1/chat/completions", method="POST", payload={"messages": []})
        assert status == 400
        assert "error" in err_400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_mate_engine_chat_template_fallback_and_stop_sequence():
    model = _DeterministicKVModel(output_token_ids=[3, 5, 6, 7, 8, 2])
    tokenizer = _TinyVocabTokenizer(use_template=False)
    engine = MateEngine(model=model, tokenizer=tokenizer, model_name="mate-fallback", use_isoquant_kv=True)

    rendered = engine.format_chat([{"role": "user", "content": "hello"}])
    assert "user: hello" in rendered
    assert rendered.endswith("assistant:")

    res = engine.chat([{"role": "user", "content": "hello"}], max_tokens=16, stop=["mate"])
    assert res["text"] == "hello from "
    assert res["finish_reason"] == "stop"
