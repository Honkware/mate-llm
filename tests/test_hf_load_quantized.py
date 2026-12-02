"""Round-trip tests for self-contained MATE HF directories and server auto-loading."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedTextConfig,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from mate import export_quantized_model, load_checkpoint, load_quantized_model, quantize_model
from mate.double_hadamard import DoubleHadamardTrellisLinear
from mate.hf import is_mate_repo
from mate.linear import TrellisLinear
from mate.moe import RoleQuantPolicy
from mate.server import _load_model_and_tokenizer


def _make_tiny_tokenizer(dst: Path, vocab_size: int = 256) -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok{i}"] = i
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    tok.save_pretrained(str(dst))
    return tok


def _make_tiny_qwen3(*, tie_word_embeddings: bool = False) -> Qwen3ForCausalLM:
    torch.manual_seed(11)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.float32).eval()
    return model


def _make_tiny_gemma4() -> Gemma4UnifiedForCausalLM:
    torch.manual_seed(23)
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        global_head_dim=32,
        layer_types=["sliding_attention", "full_attention"],
        tie_word_embeddings=True,
    )
    model = Gemma4UnifiedForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():
        model.model.layers[0].layer_scalar.fill_(1.75)
        model.model.layers[1].layer_scalar.fill_(0.35)
    return model


def _save_self_contained_mate_dir(
    model: nn.Module,
    dst: Path,
    *,
    bits: int,
    double_hadamard: bool = False,
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    quantize_model(
        model,
        policy=RoleQuantPolicy(dense_bits=bits, trellis_depth=8),
        mode="mse",
        double_hadamard=double_hadamard,
        lm_head_mode="skip",
        seed=17,
    )
    export_quantized_model(model, str(dst / "model.mate.safetensors"), include_unquantized=True)
    model.config.save_pretrained(str(dst))
    cfg_path = dst / "config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_obj["quantization_config"] = {
        "quant_method": "mate",
        "bits": bits,
        "bits_per_weight": float(bits) + 0.12,
        "quant_mode": "mse",
    }
    cfg_path.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
    _make_tiny_tokenizer(dst, vocab_size=model.config.vocab_size)


def test_load_quantized_model_roundtrip_exact_logits(tmp_path: Path) -> None:
    src = _make_tiny_qwen3(tie_word_embeddings=False)
    repo_dir = tmp_path / "qwen3-mate-3b"
    _save_self_contained_mate_dir(src, repo_dir, bits=3, double_hadamard=False)

    assert is_mate_repo(repo_dir) is True

    inp = torch.tensor([[1, 5, 17, 42, 99]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = src(input_ids=inp).logits

    loaded, tok = load_quantized_model(repo_dir, device="cpu", dtype=torch.float32)
    assert tok.vocab_size == 256
    assert any(isinstance(m, TrellisLinear) for m in loaded.modules())
    assert all(p.device.type == "cpu" for p in loaded.parameters())

    with torch.no_grad():
        got_logits = loaded(input_ids=inp).logits

    assert torch.allclose(ref_logits, got_logits, atol=1e-5, rtol=1e-5)


def test_load_quantized_model_double_hadamard_roundtrip(tmp_path: Path) -> None:
    src = _make_tiny_qwen3(tie_word_embeddings=True)
    repo_dir = tmp_path / "qwen3-mate-dh-4b"
    _save_self_contained_mate_dir(src, repo_dir, bits=4, double_hadamard=True)

    inp = torch.tensor([[1, 8, 21, 64]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = src(input_ids=inp).logits

    loaded, _ = load_quantized_model(repo_dir, device="cpu", dtype=torch.float32)
    assert any(isinstance(m, DoubleHadamardTrellisLinear) for m in loaded.modules())

    with torch.no_grad():
        got_logits = loaded(input_ids=inp).logits

    assert torch.allclose(ref_logits, got_logits, atol=1e-5, rtol=1e-5)


def test_load_quantized_model_preserves_persistent_buffers_and_embed_scale(tmp_path: Path) -> None:
    src = _make_tiny_gemma4()
    repo_dir = tmp_path / "gemma4-mate-3b"
    _save_self_contained_mate_dir(src, repo_dir, bits=3, double_hadamard=False)

    _, extra, _ = load_checkpoint(str(repo_dir / "model.mate.safetensors"))
    assert "model.layers.0.layer_scalar" in extra
    assert "model.layers.1.layer_scalar" in extra
    assert "model.embed_tokens.embed_scale" not in extra
    assert not any("inv_freq" in k or k.endswith(".attention_scaling") for k in extra)

    inp = torch.tensor([[1, 5, 17, 42, 99]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = src(input_ids=inp).logits
    assert float(ref_logits.abs().max()) > 0.0

    loaded, _ = load_quantized_model(repo_dir, device="cpu", dtype=torch.float32)
    assert all(b.device.type == "cpu" for _, b in loaded.named_buffers())
    assert torch.allclose(
        loaded.model.embed_tokens.embed_scale,
        src.model.embed_tokens.embed_scale,
        atol=1e-6,
    )
    assert torch.allclose(loaded.model.layers[0].layer_scalar, torch.tensor([1.75]))
    assert torch.allclose(loaded.model.layers[1].layer_scalar, torch.tensor([0.35]))

    with torch.no_grad():
        got_logits = loaded(input_ids=inp).logits

    assert torch.allclose(ref_logits, got_logits, atol=1e-5, rtol=1e-5)


def test_server_loader_autodetects_self_contained_mate_dir(tmp_path: Path) -> None:
    src = _make_tiny_qwen3(tie_word_embeddings=False)
    repo_dir = tmp_path / "qwen3-mate-serve"
    _save_self_contained_mate_dir(src, repo_dir, bits=3)

    loaded, tok = _load_model_and_tokenizer(str(repo_dir), device="cpu", dtype="fp32")
    assert tok.vocab_size == 256
    assert any(isinstance(m, TrellisLinear) for m in loaded.modules())

    inp = torch.tensor([[1, 10, 20]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = src(input_ids=inp).logits
        got_logits = loaded(input_ids=inp).logits
    assert torch.allclose(ref_logits, got_logits, atol=1e-5, rtol=1e-5)


def test_load_quantized_model_rejects_file_path(tmp_path: Path) -> None:
    dummy = tmp_path / "model.mate.safetensors"
    dummy.write_bytes(b"")
    # is_mate_repo recognizes standalone .mate.safetensors files for `mate run`,
    # while load_quantized_model still rejects standalone file paths.
    assert is_mate_repo(dummy) is True
    with pytest.raises(ValueError, match="Expected a directory or HF repo id"):
        load_quantized_model(dummy, device="cpu")
