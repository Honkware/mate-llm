"""Tests for 4-stage local-first model resolver and pre-quantized CLI launch flow."""
from __future__ import annotations

import json
from pathlib import Path
import struct
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from mate.auto_fit import HardwareInfo, plan_model_fit, resolve_model_info
from mate.cli import build_parser, main
from mate.model_resolver import (
    GatedRepoError,
    ModelNotFoundError,
    OfflineCacheMissError,
    inspect_checkpoint_summary,
    inspect_safetensors_header,
    normalize_model_spec,
    read_gguf_header_local,
    read_safetensors_header_local,
    read_safetensors_header_remote,
    resolve_model_target,
)


HW_24GB = HardwareInfo(
    has_cuda=True,
    gpu_name="NVIDIA L4",
    gpu_count=1,
    vram_total_gb=24.0,
    vram_free_gb=24.0,
    compute_capability="sm_89",
    ram_total_gb=64.0,
    ram_avail_gb=56.0,
    cpu_cores=12,
    cpu_isa="avx512_vnni",
)

HW_8GB = HardwareInfo(
    has_cuda=True,
    gpu_name="RTX 4060 8GB",
    gpu_count=1,
    vram_total_gb=8.0,
    vram_free_gb=8.0,
    compute_capability="sm_89",
    ram_total_gb=32.0,
    ram_avail_gb=28.0,
    cpu_cores=8,
    cpu_isa="avx2",
)

QWEN3_8B_CONFIG = {
    "model_type": "qwen3",
    "num_hidden_layers": 36,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
    "tie_word_embeddings": False,
}


def _write_fake_mate_safetensors(path: Path, *, num_layers: int = 2) -> dict[str, object]:
    """Write a valid safetensors header with dummy zero-byte payload slices."""
    layers_meta: dict[str, dict[str, object]] = {}
    header: dict[str, object] = {}
    offset = 0
    for i in range(num_layers):
        name = f"model.layers.{i}.self_attn.q_proj"
        layers_meta[name] = {
            "out_features": 256,
            "in_features": 256,
            "padded_in": 256,
            "bits": 4,
            "trellis_depth": 10,
            "a0": 0,
            "a1": 0,
            "i8_scale": 1.0,
            "role": "dense",
            "codec": "cptc_tqir",
            "subspace_dim": 256,
        }
        # 256*256*4 / 8 = 32768 bytes packed, 256*4 = 1024 bytes scales, 16B lut_i8, 256B signs_in.
        for suffix, nbytes, dtype, shape in (
            (".packed", 32768, "U8", [32768]),
            (".tile_scales", 1024, "F32", [256]),
            (".lut_i8", 16, "I8", [16]),
            (".signs_in", 256, "I8", [256]),
        ):
            header[f"{name}{suffix}"] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes

    header["__extra__.model.norm.weight"] = {
        "dtype": "F16",
        "shape": [256],
        "data_offsets": [offset, offset + 512],
    }
    offset += 512
    header["__metadata__"] = {
        "format": "mate-cptc-tqir-v1",
        "layers": json.dumps(layers_meta),
        "model": json.dumps({"arch": "qwen3", "bits": 4}),
    }
    header_bytes = json.dumps(header).encode("utf-8")
    # Write only the header prefix + JSON header (zero payload bytes needed for header-only reads).
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)
    return header


def _write_minimal_gguf(path: Path) -> None:
    def _gguf_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        (_gguf_str("general.architecture"), struct.pack("<I", 8), _gguf_str("llama")),
        (_gguf_str("llama.block_count"), struct.pack("<I", 4), struct.pack("<I", 32)),
        (_gguf_str("llama.embedding_length"), struct.pack("<I", 4), struct.pack("<I", 4096)),
        (_gguf_str("llama.feed_forward_length"), struct.pack("<I", 4), struct.pack("<I", 11008)),
        (_gguf_str("llama.attention.head_count"), struct.pack("<I", 4), struct.pack("<I", 32)),
        (_gguf_str("llama.attention.head_count_kv"), struct.pack("<I", 4), struct.pack("<I", 8)),
        (_gguf_str("llama.context_length"), struct.pack("<I", 4), struct.pack("<I", 8192)),
    ]
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, t, v in kvs:
        buf += k + t + v
    path.write_bytes(bytes(buf))


def test_normalize_model_spec_strips_hf_prefixes() -> None:
    assert normalize_model_spec("hf.co/Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
    assert normalize_model_spec("HF.CO/Honkware/Qwen3-8B-MATE-4b/") == "Honkware/Qwen3-8B-MATE-4b"
    assert normalize_model_spec("https://huggingface.co/Qwen/Qwen3-4B") == "Qwen/Qwen3-4B"
    assert normalize_model_spec("qwen3-8b") == "qwen3-8b"


def test_stage1_local_mate_index_exact_bytes_and_prequantized_fit(tmp_path: Path) -> None:
    model_dir = tmp_path / "qwen3_8b_mate_sharded"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(QWEN3_8B_CONFIG), encoding="utf-8")
    mate_index = {
        "format": "mate-stream-v1",
        "profile": "qwen3_8b_4b_mate",
        "architecture": "qwen3",
        "stats": {
            "layers_quantized": 252,
            "original_bytes": 16_380_000_000,
            "quantized_bytes": 4_120_000_000,
            "experts_mate_bytes": 0,
            "engram_ngq2_bytes": 0,
            "by_role": {"dense": 252},
            "bit_histogram": {"4": 252},
        },
    }
    (model_dir / "mate_index.json").write_text(json.dumps(mate_index), encoding="utf-8")

    resolved = resolve_model_target(model_dir)
    assert resolved.source_kind == "local_dir"
    assert resolved.checkpoint.is_prequantized is True
    assert resolved.checkpoint.checkpoint_format == "mate_sharded"
    assert resolved.checkpoint.total_weight_bytes == 4_120_000_000
    assert resolved.checkpoint.has_mate_index is True

    plan = plan_model_fit(model_dir, HW_24GB, target_ctx=8192)
    assert plan.is_prequantized is True
    assert plan.weight_mode == "prequantized_mate"
    assert plan.weights_gb == pytest.approx(4.12, abs=0.01)
    assert plan.quant_profile == "qwen3_8b_4b_mate"
    flags = plan.to_cli_flags()
    assert flags["quantize_bits"] is None
    assert flags["is_prequantized"] is True


def test_stage1_header_only_safetensors_and_gguf_inspection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sf_path = tmp_path / "model.mate.safetensors"
    _write_fake_mate_safetensors(sf_path, num_layers=2)

    header = read_safetensors_header_local(sf_path)
    info = inspect_safetensors_header(header, source=str(sf_path))
    assert info["is_mate"] is True
    assert info["quantized_layers"] == 2
    assert info["extra_tensors"] == 1
    assert info["total_params"] == 2 * 256 * 256
    assert info["compressed_bytes"] == 2 * (32768 + 1024 + 16 + 256)
    assert info["model_meta"] == {"arch": "qwen3", "bits": 4}

    # mate inspect must use header-only path and never fail on a header-only file.
    main(["inspect", str(sf_path)])
    out = json.loads(capsys.readouterr().out)
    assert out["quantized_layers"] == 2
    assert out["extra_tensors"] == 1
    assert out["total_params"] == 2 * 256 * 256

    gguf_path = tmp_path / "tiny.gguf"
    _write_minimal_gguf(gguf_path)
    kv = read_gguf_header_local(gguf_path)
    assert kv["general.architecture"] == "llama"
    assert kv["llama.block_count"] == 32
    resolved_gguf = resolve_model_target(gguf_path)
    assert resolved_gguf.checkpoint.checkpoint_format == "gguf"
    assert resolved_gguf.checkpoint.is_prequantized is True

    # Missing explicit path raises FileNotFoundError immediately.
    with pytest.raises(FileNotFoundError):
        resolve_model_target(str(tmp_path / "does_not_exist"))


def test_stage2_local_hf_cache_hit_offline_without_offline_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap_dir = tmp_path / "hf_cache_snap"
    snap_dir.mkdir()
    (snap_dir / "config.json").write_text(json.dumps(QWEN3_8B_CONFIG), encoding="utf-8")
    _write_fake_mate_safetensors(snap_dir / "model.mate.safetensors", num_layers=4)

    import mate.model_resolver as resolver_mod

    monkeypatch.setattr(resolver_mod, "_probe_hf_cache_dir", lambda repo_id: snap_dir if repo_id == "Honkware/Qwen3-8B-MATE-4b" else None)

    def _forbid_online(_repo_id: str):
        raise AssertionError("network fetch must not be called when local HF cache hits")

    monkeypatch.setattr(resolver_mod, "_fetch_hf_online_metadata", _forbid_online)

    # Works with hf.co/ prefix and WITHOUT --offline; zero network calls.
    resolved = resolve_model_target("hf.co/Honkware/Qwen3-8B-MATE-4b", offline=False)
    assert resolved.source_kind == "hf_cache"
    assert resolved.canonical_target == "Honkware/Qwen3-8B-MATE-4b"
    assert resolved.checkpoint.is_prequantized is True
    assert resolved.checkpoint.checkpoint_format == "mate_single"


def test_stage3_strict_offline_miss_raises_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mate.model_resolver as resolver_mod

    monkeypatch.setattr(resolver_mod, "_probe_hf_cache_dir", lambda _repo_id: None)

    with pytest.raises(OfflineCacheMissError, match="mate pull some-org/uncached-model"):
        resolve_model_target("some-org/uncached-model", offline=True)

    # Also honored via HF_HUB_OFFLINE=1 and MATE_OFFLINE=1 without --offline flag.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(OfflineCacheMissError):
        resolve_model_info("some-org/uncached-model")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    monkeypatch.setenv("MATE_OFFLINE", "1")
    with pytest.raises(OfflineCacheMissError):
        resolve_model_target("some-org/uncached-model")


def test_stage3_online_metadata_and_clear_401_404_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mate.model_resolver as resolver_mod

    monkeypatch.setattr(resolver_mod, "_probe_hf_cache_dir", lambda _repo_id: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("MATE_OFFLINE", raising=False)

    # Remote Range request error translation (401 -> GatedRepoError, 404 -> ModelNotFoundError).
    def _fake_urlopen_401(req, timeout=15.0):
        raise HTTPError(req.full_url, 401, "Unauthorized", hdrs=None, fp=None)

    monkeypatch.setattr(resolver_mod, "urlopen", _fake_urlopen_401)
    with pytest.raises(GatedRepoError, match="HF_TOKEN"):
        read_safetensors_header_remote("https://huggingface.co/org/private/resolve/main/model.mate.safetensors")

    def _fake_urlopen_404(req, timeout=15.0):
        raise HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=None)

    monkeypatch.setattr(resolver_mod, "urlopen", _fake_urlopen_404)
    with pytest.raises(ModelNotFoundError, match="404"):
        read_safetensors_header_remote("https://huggingface.co/org/missing/resolve/main/model.mate.safetensors")

    # Online HF metadata fetch for a pre-quantized MATE repo via HfApi.
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(QWEN3_8B_CONFIG), encoding="utf-8")
    idx_file = tmp_path / "mate_index.json"
    idx_file.write_text(
        json.dumps(
            {
                "format": "mate-stream-v1",
                "profile": "qwen3_8b_4b",
                "stats": {
                    "layers_quantized": 252,
                    "original_bytes": 16_000_000_000,
                    "quantized_bytes": 4_200_000_000,
                    "experts_mate_bytes": 0,
                    "engram_ngq2_bytes": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    import huggingface_hub

    class _FakeApi:
        def model_info(self, repo_id: str, files_metadata: bool = False):
            if repo_id == "org/gated-model":
                err = RuntimeError("401 Client Error: Unauthorized")
                err.response = SimpleNamespace(status_code=401)
                raise err
            if repo_id == "org/nonexistent-model":
                err = RuntimeError("404 Client Error: Not Found")
                err.response = SimpleNamespace(status_code=404)
                raise err
            return SimpleNamespace(
                siblings=[
                    SimpleNamespace(rfilename="config.json", size=800),
                    SimpleNamespace(rfilename="mate_index.json", size=12000),
                ]
            )

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, filename: str(cfg_file if filename == "config.json" else idx_file),
    )

    with pytest.raises(GatedRepoError):
        resolve_model_info("org/gated-model")

    with pytest.raises(ModelNotFoundError):
        resolve_model_info("org/nonexistent-model")

    resolved = resolve_model_target("Honkware/Qwen3-8B-MATE-4b")
    assert resolved.source_kind == "hf_online"
    assert resolved.checkpoint.is_prequantized is True
    assert resolved.checkpoint.total_weight_bytes == 4_200_000_000


def test_stage4_shorthand_alias_cache_first_and_offline_catalog_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import mate.model_resolver as resolver_mod

    # When uncached and offline, bare alias falls back to MODEL_CATALOG so mate fit qwen3-8b passes.
    monkeypatch.setattr(resolver_mod, "_probe_hf_cache_dir", lambda _repo_id: None)
    main(["fit", "qwen3-8b", "--offline", "--vram-gb", "24", "--ram-gb", "64", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["canonical_target"] == "Qwen/Qwen3-8B"
    assert data["weight_mode"] == "cptc_4b"

    # When cached locally, bare alias hits Stage 2 cache with zero network.
    snap_dir = tmp_path / "cached_qwen3_8b"
    snap_dir.mkdir()
    (snap_dir / "config.json").write_text(json.dumps(QWEN3_8B_CONFIG), encoding="utf-8")
    monkeypatch.setattr(
        resolver_mod,
        "_probe_hf_cache_dir",
        lambda repo_id: snap_dir if repo_id == "Qwen/Qwen3-8B" else None,
    )
    resolved = resolve_model_target("qwen3-8b", offline=True)
    assert resolved.source_kind == "hf_cache"
    assert resolved.canonical_target == "Qwen/Qwen3-8B"
    assert resolved.from_alias is True


def test_mate_run_prequantized_checkpoint_passes_quantize_bits_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snap_dir = tmp_path / "cached_mate_4b"
    snap_dir.mkdir()
    (snap_dir / "config.json").write_text(json.dumps(QWEN3_8B_CONFIG), encoding="utf-8")
    _write_fake_mate_safetensors(snap_dir / "model.mate.safetensors", num_layers=4)

    import mate.model_resolver as resolver_mod
    import mate.server as server_mod

    monkeypatch.setattr(
        resolver_mod,
        "_probe_hf_cache_dir",
        lambda repo_id: snap_dir if repo_id == "Honkware/Qwen3-8B-MATE-4b" else None,
    )

    captured_load: dict[str, object] = {}

    def _fake_load(model_id_or_path, **kwargs):
        captured_load["model_id_or_path"] = model_id_or_path
        captured_load.update(kwargs)
        return ("fake_model", "fake_tok")

    class _FakeEngine:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def stream_chat(self, messages, max_tokens=256, temperature=0.7):
            yield SimpleNamespace(text="ok")

    monkeypatch.setattr(server_mod, "_load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(server_mod, "MateEngine", _FakeEngine)

    main(
        [
            "run",
            "hf.co/Honkware/Qwen3-8B-MATE-4b",
            "-p",
            "Hello",
            "--vram-gb",
            "24",
            "--ram-gb",
            "64",
        ]
    )
    _ = capsys.readouterr()
    assert captured_load["model_id_or_path"] == "Honkware/Qwen3-8B-MATE-4b"
    assert captured_load["quantize_bits"] is None

    # --no-auto-fit bypasses auto_fit and forwards explicit flags directly.
    captured_serve: dict[str, object] = {}
    monkeypatch.setattr(server_mod, "serve_model", lambda **kw: captured_serve.update(kw))
    main(["serve", "hf.co/Honkware/Qwen3-8B-MATE-4b", "--no-auto-fit", "--max-seq-len", "2048", "--offline"])
    assert captured_serve["model_id_or_path"] == "Honkware/Qwen3-8B-MATE-4b"
    assert captured_serve["max_seq_len"] == 2048
    assert captured_serve["quantize_bits"] is None
    assert captured_serve["offline"] is True


def test_cli_pull_and_ls_subcommands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    assert parser.parse_args(["pull", "Qwen/Qwen3-8B"]).cmd == "pull"
    assert parser.parse_args(["ls", "--json"]).cmd == "ls"

    # mate pull refuses when --offline is active.
    with pytest.raises(OfflineCacheMissError):
        main(["pull", "Qwen/Qwen3-8B", "--offline"])

    import huggingface_hub

    pulled: dict[str, object] = {}

    def _fake_snapshot(repo_id: str, revision=None):
        pulled["repo_id"] = repo_id
        pulled["revision"] = revision
        return str(tmp_path / "snap")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)
    main(["pull", "hf.co/Qwen/Qwen3-8B", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["repo_id"] == "Qwen/Qwen3-8B"
    assert pulled["repo_id"] == "Qwen/Qwen3-8B"

    fake_cache = SimpleNamespace(
        repos=[
            SimpleNamespace(
                repo_id="Honkware/Qwen3-8B-MATE-4b",
                repo_type="model",
                size_on_disk=4_200_000_000,
                revisions=[
                    SimpleNamespace(
                        files=[SimpleNamespace(file_name="model.mate.safetensors")]
                    )
                ],
            ),
            SimpleNamespace(
                repo_id="Qwen/Qwen3-8B",
                repo_type="model",
                size_on_disk=16_000_000_000,
                revisions=[
                    SimpleNamespace(
                        files=[SimpleNamespace(file_name="config.json")]
                    )
                ],
            ),
        ]
    )
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: fake_cache)
    main(["ls", "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2
    assert rows[0]["repo_id"] == "Honkware/Qwen3-8B-MATE-4b"
    assert rows[0]["format"] == "mate_single"
    assert rows[1]["repo_id"] == "Qwen/Qwen3-8B"
    assert rows[1]["format"] == "hf"
