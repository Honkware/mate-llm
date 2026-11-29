"""Tests for the v2-M2 C++20 runtime headers (arena, safetensors_mmap, tokenizer, jinja)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import jinja2
import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_INCLUDE = REPO_ROOT / "mate" / "csrc" / "runtime"

HARNESS_CPP = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "arena.hpp"
#include "jinja.hpp"
#include "safetensors_mmap.hpp"
#include "tokenizer.hpp"

using namespace mate::runtime;

static int test_arena() {
    VramArena arena(8192);
    assert(arena.capacity() >= 8192);
    assert(arena.used() == 0);
    assert(!arena.is_device());

    void* p0 = arena.alloc(13);
    void* p1 = arena.alloc(37);
    assert(reinterpret_cast<uintptr_t>(p0) % 256 == 0);
    assert(reinterpret_cast<uintptr_t>(p1) % 256 == 0);
    assert(static_cast<uint8_t*>(p1) - static_cast<uint8_t*>(p0) == 256);

    ArenaMark m = arena.mark();
    void* p2 = arena.alloc(512, 512);
    assert(reinterpret_cast<uintptr_t>(p2) % 512 == 0);
    assert(arena.used() > m.offset);

    {
        ScopedArenaMark scoped(arena);
        void* tmp = arena.alloc(1024);
        assert(tmp != nullptr);
        assert(arena.used() >= m.offset + 1024);
    }
    assert(arena.used() == static_cast<size_t>(static_cast<uint8_t*>(p2) - static_cast<uint8_t*>(arena.base_ptr())) + 512);

    arena.reset(m);
    assert(arena.used() == m.offset);
    void* p3 = arena.alloc(64);
    assert(p3 == p2 || reinterpret_cast<uintptr_t>(p3) % 256 == 0);

    // OOM returns nullptr from try_alloc.
    assert(arena.try_alloc(1 << 20) == nullptr);

    // KvPagePool backed by arena: O(1) alloc, exhaustion, double-free guard, reuse.
    arena.reset();
    KvPagePool pool(arena, 4, 100);
    assert(pool.total_pages() == 4);
    assert(pool.free_count() == 4);
    assert(pool.used_count() == 0);
    assert(pool.page_stride() == 256);

    int32_t ids[4];
    for (int i = 0; i < 4; ++i) {
        ids[i] = pool.alloc_page();
        assert(ids[i] >= 0 && ids[i] < 4);
        assert(reinterpret_cast<uintptr_t>(pool.page_ptr(ids[i])) % 256 == 0);
    }
    assert(pool.free_count() == 0);
    assert(pool.used_count() == 4);
    assert(pool.alloc_page() == KvPagePool::kInvalidPage);

    assert(pool.free_page(ids[1]));
    assert(!pool.free_page(ids[1]));  // double-free rejected
    assert(!pool.free_page(-1));
    assert(!pool.free_page(4));
    assert(pool.free_count() == 1);
    assert(pool.used_count() == 3);

    int32_t reused = pool.alloc_page();
    assert(reused == ids[1]);
    assert(pool.free_count() == 0);
    assert(pool.alloc_page() == KvPagePool::kInvalidPage);

    pool.reset();
    assert(pool.free_count() == 4);
    assert(pool.used_count() == 0);

    std::cout << "ARENA_OK\n";
    return 0;
}

static int test_safetensors(const std::string& path, const std::string& expected_fmt, int expected_ver,
                            int expected_fh, const std::string& check_tensor, const std::string& dump_path) {
    SafetensorsMmap st(path);
    assert(st.is_open());
    assert(st.format() == expected_fmt);
    assert(st.format_version() == expected_ver);
    assert((st.has_folded_hadamard() ? 1 : 0) == expected_fh);

    const TensorInfo& info = st.tensor(check_tensor);
    assert(info.data != nullptr);
    assert(info.nbytes > 0);

    // Exercise upload_to_device (CPU memcpy fallback when !MATE_HAS_CUDA).
    std::vector<uint8_t> dst(info.nbytes);
    st.upload_to_device(check_tensor, dst.data(), nullptr);
    assert(std::memcmp(dst.data(), info.data, info.nbytes) == 0);

    // Write uploaded bytes to dump_path so Python can verify exact byte parity.
    std::ofstream ofs(dump_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(dst.data()), static_cast<std::streamsize>(dst.size()));

    // Verify layer metadata parsing.
    const MateLayerMeta* lm = st.find_layer_meta("model.layers.0.self_attn.q_proj");
    assert(lm != nullptr);
    std::cout << "ST_OK bits=" << lm->bits
              << " svh=" << (lm->has_svh ? 1 : 0)
              << " aligned64=" << (info.is_64b_aligned ? 1 : 0)
              << " dtype=" << info.dtype
              << " nbytes=" << info.nbytes << "\n";
    return 0;
}

static int test_tokenizer(const std::string& tok_path, const std::string& mode,
                          int flag, const std::string& text_path) {
    HfTokenizer tok = HfTokenizer::from_file(tok_path);
    std::ifstream ifs(text_path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string payload = oss.str();

    if (mode == "encode") {
        const auto ids = tok.encode(payload, flag != 0);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << ids[i];
        }
        std::cout << "\n";
    } else if (mode == "decode") {
        std::vector<int32_t> ids;
        std::stringstream ss(payload);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) ids.push_back(std::stoi(item));
        }
        std::cout << tok.decode(ids, flag != 0);
    } else {
        throw std::runtime_error("unknown tokenizer mode");
    }
    return 0;
}

static int test_jinja(const std::string& tmpl_path, const std::string& ctx_path) {
    std::ifstream tfs(tmpl_path, std::ios::binary);
    std::ostringstream toss;
    toss << tfs.rdbuf();
    std::ifstream cfs(ctx_path, std::ios::binary);
    std::ostringstream coss;
    coss << cfs.rdbuf();

    JinjaTemplate tmpl(toss.str());
    std::cout << tmpl.render_json_context(coss.str());
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string cmd = argv[1];
    if (cmd == "arena") {
        return test_arena();
    }
    if (cmd == "safetensors" && argc == 8) {
        return test_safetensors(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]),
                                argv[6], argv[7]);
    }
    if (cmd == "tokenizer" && argc == 6) {
        return test_tokenizer(argv[2], argv[3], std::stoi(argv[4]), argv[5]);
    }
    if (cmd == "jinja" && argc == 4) {
        return test_jinja(argv[2], argv[3]);
    }
    return 3;
}
"""


@pytest.fixture(scope="module")
def cpp_harness(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build_dir = tmp_path_factory.mktemp("mate_v2_cpp_core")
    src = build_dir / "harness.cpp"
    exe = build_dir / "harness"
    src.write_text(HARNESS_CPP, encoding="utf-8")

    cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{RUNTIME_INCLUDE}",
        str(src),
        "-o",
        str(exe),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Compile failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stderr.strip() == "", f"Unexpected compiler warnings:\n{proc.stderr}"
    return exe


def test_arena_and_kv_page_pool(cpp_harness: Path) -> None:
    proc = subprocess.run([str(cpp_harness), "arena"], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "ARENA_OK"


@pytest.mark.parametrize("version", [1, 2])
def test_safetensors_mmap_v1_v2(cpp_harness: Path, tmp_path: Path, version: int) -> None:
    ckpt_path = tmp_path / f"model_v{version}.mate.safetensors"
    dump_path = tmp_path / f"dump_v{version}.bin"

    torch.manual_seed(100 + version)
    packed = torch.randint(0, 255, (16, 32), dtype=torch.uint8)
    tile_scales = torch.randn((16, 4), dtype=torch.float32)
    tensors = {
        "model.layers.0.self_attn.q_proj.packed": packed,
        "model.layers.0.self_attn.q_proj.tile_scales": tile_scales,
    }
    layers_meta = {
        "model.layers.0.self_attn.q_proj": {
            "out_features": 128,
            "in_features": 256,
            "padded_in": 256,
            "bits": 4 if version == 1 else 3,
            "trellis_depth": 4,
            "a0": 0.25,
            "a1": 0.75,
            "i8_scale": 127.0,
            "role": "q_proj",
            "codec": "trellis4" if version == 1 else "trellis3",
            "subspace_dim": 16,
        }
    }
    model_meta: dict[str, object] = {"arch": "qwen3"}
    if version == 2:
        tensors["model.layers.0.self_attn.q_proj.svh"] = torch.linspace(0.5, 1.5, 128, dtype=torch.float32)
        model_meta["folded_hadamard"] = {"r1": True, "r2": True}

    fmt = f"mate-cptc-tqir-v{version}"
    metadata = {
        "format": fmt,
        "layers": json.dumps(layers_meta),
        "model": json.dumps(model_meta),
    }
    save_file(tensors, str(ckpt_path), metadata=metadata)

    check_name = "model.layers.0.self_attn.q_proj.tile_scales"
    proc = subprocess.run(
        [
            str(cpp_harness),
            "safetensors",
            str(ckpt_path),
            fmt,
            str(version),
            "1" if version == 2 else "0",
            check_name,
            str(dump_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.strip()
    expected_bits = 4 if version == 1 else 3
    expected_svh = 1 if version == 2 else 0
    assert f"ST_OK bits={expected_bits} svh={expected_svh}" in out
    assert "dtype=F32" in out
    assert f"nbytes={tile_scales.numel() * 4}" in out

    # Exact byte-for-byte parity with the PyTorch source tensor.
    expected_bytes = tile_scales.contiguous().numpy().tobytes()
    actual_bytes = dump_path.read_bytes()
    assert actual_bytes == expected_bytes


def _build_synthetic_bpe_tokenizer(path: Path) -> Tokenizer:
    # Build complete 256-byte GPT-2 byte-level base alphabet plus deterministic merges.
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_chars = [chr(c) for c in cs]
    b2u = dict(zip(bs, byte_chars))

    vocab: dict[str, int] = {}
    for ch in byte_chars:
        vocab[ch] = len(vocab)

    def bpe_str(s: str) -> str:
        return "".join(b2u[b] for b in s.encode("utf-8"))

    merges: list[tuple[str, str]] = []
    # Add merges for common substrings ("he", "ll", "hel", "hello", " world", "café", "你好").
    merge_specs = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        (b2u[32], "w"),
        (b2u[32] + "w", "o"),
        (b2u[32] + "wo", "r"),
        (b2u[32] + "wor", "l"),
        (b2u[32] + "worl", "d"),
        ("'", "t"),
        (bpe_str("c"), bpe_str("a")),
        (bpe_str("ca"), bpe_str("f")),
    ]
    for a, b in merge_specs:
        merges.append((a, b))
        merged = a + b
        if merged not in vocab:
            vocab[merged] = len(vocab)

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<think>", "</think>"])
    tok.save(str(path))
    return tok


def _build_synthetic_unigram_tokenizer(path: Path) -> Tokenizer:
    # Unigram vocab with metaspace pieces and overlapping multi-path scores for Viterbi DP.
    pieces = [
        ("<unk>", 0.0),
        ("<bos>", 0.0),
        ("<eos>", 0.0),
        ("\u2581", -2.0),
        ("\u2581hello", -1.2),
        ("\u2581hel", -2.5),
        ("lo", -2.5),
        ("\u2581world", -1.1),
        ("\u2581wor", -3.0),
        ("ld", -3.0),
        ("\u2581mate", -1.5),
        ("m", -4.0),
        ("a", -4.0),
        ("t", -4.0),
        ("e", -4.0),
        ("h", -4.0),
        ("l", -4.0),
        ("o", -4.0),
        ("w", -4.0),
        ("r", -4.0),
        ("d", -4.0),
        ("!", -2.2),
        (".", -2.2),
        ("\n", -1.8),
        ("2", -2.0),
    ]
    tok = Tokenizer(models.Unigram(pieces, unk_id=0))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")
    tok.add_special_tokens(["<bos>", "<eos>", "<|turn>", "<|channel>thought"])
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A",
        special_tokens=[("<bos>", tok.token_to_id("<bos>"))],
    )
    tok.save(str(path))
    return tok


def test_tokenizer_bpe_parity(cpp_harness: Path, tmp_path: Path) -> None:
    tok_path = tmp_path / "bpe_tokenizer.json"
    hf_tok = _build_synthetic_bpe_tokenizer(tok_path)

    samples = [
        "hello world",
        "<|im_start|>user\nhello world, don't stop!<|im_end|>\n<|im_start|>assistant\n<think>caf\u00e9 \u4f60\u597d</think>hello",
        "   multiple   spaces\nand\ttabs 12345!",
    ]
    for idx, text in enumerate(samples):
        in_file = tmp_path / f"bpe_in_{idx}.txt"
        in_file.write_text(text, encoding="utf-8")

        expected_ids = hf_tok.encode(text, add_special_tokens=True).ids
        proc = subprocess.run(
            [str(cpp_harness), "tokenizer", str(tok_path), "encode", "1", str(in_file)],
            capture_output=True,
            text=True,
            check=True,
        )
        got_ids = [int(x) for x in proc.stdout.strip().split(",") if x]
        assert got_ids == expected_ids, f"BPE encode mismatch on sample {idx}: {got_ids} != {expected_ids}"

        ids_file = tmp_path / f"bpe_ids_{idx}.txt"
        ids_file.write_text(",".join(str(x) for x in expected_ids), encoding="utf-8")
        for skip in (False, True):
            expected_dec = hf_tok.decode(expected_ids, skip_special_tokens=skip)
            dec_proc = subprocess.run(
                [
                    str(cpp_harness),
                    "tokenizer",
                    str(tok_path),
                    "decode",
                    "1" if skip else "0",
                    str(ids_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            assert dec_proc.stdout == expected_dec, f"BPE decode mismatch (skip={skip})"


def test_tokenizer_unigram_parity(cpp_harness: Path, tmp_path: Path) -> None:
    tok_path = tmp_path / "unigram_tokenizer.json"
    hf_tok = _build_synthetic_unigram_tokenizer(tok_path)

    samples = [
        "hello world!",
        "<|turn>hello mate2.<|channel>thought\nhello world",
        "hello ??? world",
    ]
    for idx, text in enumerate(samples):
        in_file = tmp_path / f"uni_in_{idx}.txt"
        in_file.write_text(text, encoding="utf-8")

        for add_sp in (False, True):
            expected_ids = hf_tok.encode(text, add_special_tokens=add_sp).ids
            proc = subprocess.run(
                [
                    str(cpp_harness),
                    "tokenizer",
                    str(tok_path),
                    "encode",
                    "1" if add_sp else "0",
                    str(in_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            got_ids = [int(x) for x in proc.stdout.strip().split(",") if x]
            assert got_ids == expected_ids, (
                f"Unigram encode mismatch (add_sp={add_sp}) on sample {idx}: {got_ids} != {expected_ids}"
            )

            ids_file = tmp_path / f"uni_ids_{idx}_{int(add_sp)}.txt"
            ids_file.write_text(",".join(str(x) for x in expected_ids), encoding="utf-8")
            for skip in (False, True):
                expected_dec = hf_tok.decode(expected_ids, skip_special_tokens=skip)
                dec_proc = subprocess.run(
                    [
                        str(cpp_harness),
                        "tokenizer",
                        str(tok_path),
                        "decode",
                        "1" if skip else "0",
                        str(ids_file),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert dec_proc.stdout == expected_dec, (
                    f"Unigram decode mismatch (add_sp={add_sp}, skip={skip}): "
                    f"{dec_proc.stdout!r} != {expected_dec!r}"
                )


QWEN3_TEMPLATE = """\
{%- if tools %}
{{- '<|im_start|>system\\n' }}
{%- if messages[0].role == 'system' %}
{{- messages[0].content + '\\n\\n' }}
{%- endif %}
{{- '# Tools\\n' }}
{%- for tool in tools %}
{{- tool | tojson + '\\n' }}
{%- endfor %}
{{- '<|im_end|>\\n' }}
{%- else %}
{%- if messages[0].role == 'system' %}
{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}
{%- endif %}
{%- endif %}
{%- set ns = namespace(last_query_index=messages|length - 1) %}
{%- for message in messages %}
{%- if message.role == 'user' %}
{%- set ns.last_query_index = loop.index0 %}
{%- endif %}
{%- endfor %}
{%- for message in messages %}
{%- if message.role == 'user' or (message.role == 'system' and not loop.first) %}
{{- '<|im_start|>' + message.role + '\\n' + message.content.strip() + '<|im_end|>\\n' }}
{%- elif message.role == 'assistant' %}
{%- set content = message.content %}
{%- if '</think>' in content %}
{%- set content = content.split('</think>')[-1].strip() %}
{%- endif %}
{{- '<|im_start|>assistant\\n' + content }}
{%- if message.tool_calls is defined %}
{%- for tc in message.tool_calls %}
{{- '\\n<tool_call>' }}
{{- tc.function | tojson }}
{{- '</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\\n\\n</think>\\n\\n' }}
{%- else %}
{{- '<think>\\n' }}
{%- endif %}
{%- endif %}"""


GEMMA4_TEMPLATE = """\
{{- '<bos>' }}
{%- set ns = namespace(system_prompt='') %}
{%- if messages[0]['role'] == 'system' %}
{%- set ns.system_prompt = messages[0]['content'] | trim %}
{%- set loop_messages = messages[1:] %}
{%- else %}
{%- set loop_messages = messages %}
{%- endif %}
{%- for message in loop_messages %}
{%- set role = 'model' if message['role'] == 'assistant' else message['role'] %}
{{- '<|turn>' + role + '\\n' }}
{%- if loop.first and ns.system_prompt %}
{{- ns.system_prompt + '\\n\\n' }}
{%- endif %}
{%- if message['role'] == 'assistant' and message['content'].startswith('<|channel>thought') %}
{{- message['content'] }}
{%- else %}
{{- message['content'].strip() }}
{%- endif %}
{{- '<turn|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|turn>model\\n' }}
{%- if enable_thinking %}
{{- '<|channel>thought\\n' }}
{%- endif %}
{%- endif %}"""


INKLING_TEMPLATE = """\
{%- set effort = reasoning_effort if reasoning_effort is defined else 'medium' %}
{{- '<|begin|>' }}
{%- if effort == 'high' %}
{{- '<|effort:high|>' }}
{%- elif effort == 'low' %}
{{- '<|effort:low|>' }}
{%- else %}
{{- '<|effort:medium|>' }}
{%- endif %}
{%- for m in messages %}
{{- '<|' + m.role + '|>' + m.content.strip() + '<|end|>' }}
{%- endfor %}"""


@pytest.mark.parametrize(
    "name,template_src,ctx",
    [
        (
            "qwen3_tools_thinking",
            QWEN3_TEMPLATE,
            {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "  Check Tokyo weather  "},
                    {
                        "role": "assistant",
                        "content": "<think>Need tool</think>Calling weather tool.",
                        "tool_calls": [
                            {"function": {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 2}}}
                        ],
                    },
                    {"role": "user", "content": "Thanks!"},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get forecast <C>",
                            "parameters": {"type": "object", "required": ["city"]},
                        },
                    }
                ],
                "add_generation_prompt": True,
                "enable_thinking": True,
            },
        ),
        (
            "qwen3_no_thinking",
            QWEN3_TEMPLATE,
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [],
                "add_generation_prompt": True,
                "enable_thinking": False,
            },
        ),
        (
            "gemma4_thought",
            GEMMA4_TEMPLATE,
            {
                "messages": [
                    {"role": "system", "content": "  Be concise.  "},
                    {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": "<|channel>thought\n2+2=4\n<channel|>4"},
                    {"role": "user", "content": "And 3+3?"},
                ],
                "add_generation_prompt": True,
                "enable_thinking": True,
            },
        ),
        (
            "inkling_reasoning_effort",
            INKLING_TEMPLATE,
            {
                "messages": [
                    {"role": "user", "content": "Solve x^2 = 9"},
                ],
                "reasoning_effort": "high",
            },
        ),
    ],
)
def test_jinja_parity(
    cpp_harness: Path, tmp_path: Path, name: str, template_src: str, ctx: dict[str, object]
) -> None:
    expected = jinja2.Template(template_src).render(**ctx)

    tmpl_path = tmp_path / f"{name}.jinja"
    ctx_path = tmp_path / f"{name}.json"
    tmpl_path.write_text(template_src, encoding="utf-8")
    ctx_path.write_text(json.dumps(ctx), encoding="utf-8")

    proc = subprocess.run(
        [str(cpp_harness), "jinja", str(tmpl_path), str(ctx_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == expected, (
        f"Jinja mismatch for {name}:\n--- CPP ---\n{proc.stdout!r}\n--- PY ---\n{expected!r}"
    )
