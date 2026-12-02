"""Local-first 4-stage model resolver and zero-load checkpoint header inspector."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import struct
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelResolutionError(RuntimeError):
    """Base error raised when a model target cannot be resolved."""


class OfflineCacheMissError(ModelResolutionError):
    """Raised when offline mode is active and the model is not in the local cache."""


class GatedRepoError(ModelResolutionError):
    """Raised when Hugging Face Hub returns 401/403 for a gated or private repository."""


class ModelNotFoundError(ModelResolutionError):
    """Raised when a model alias or remote repository does not exist."""


SHORT_ALIASES: dict[str, str] = {
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3:8b": "Qwen/Qwen3-8B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3:4b": "Qwen/Qwen3-4B",
    "qwen3-14b": "Qwen/Qwen3-14B",
    "qwen3:14b": "Qwen/Qwen3-14B",
    "gemma-4-12b-it": "google/gemma-4-12b-it",
    "gemma-4-12b": "google/gemma-4-12b-it",
    "gemma4-12b": "google/gemma-4-12b-it",
    "gemma4:12b": "google/gemma-4-12b-it",
    "qwen3.8-27b": "Qwen/Qwen3.8-27B",
    "qwen3.8:27b": "Qwen/Qwen3.8-27B",
    "qwen38-27b": "Qwen/Qwen3.8-27B",
    "qwen3.5-27b": "Qwen/Qwen3.8-27B",
    "qwen3.5:27b": "Qwen/Qwen3.8-27B",
    "inkling-2-mini": "thinkingmachines/Inkling-2-Mini",
    "inkling2-mini": "thinkingmachines/Inkling-2-Mini",
    "inkling2:mini": "thinkingmachines/Inkling-2-Mini",
    "inkling": "thinkingmachines/Inkling-2-Mini",
    "qwen3.8-flash-next": "Qwen/Qwen3.8-Flash-Next",
    "qwen3.8:flash-next": "Qwen/Qwen3.8-Flash-Next",
    "qwen38-flash-next": "Qwen/Qwen3.8-Flash-Next",
    "flash-next": "Qwen/Qwen3.8-Flash-Next",
    "hy4-flash": "tencent/Hy4-Flash",
    "hy4:flash": "tencent/Hy4-Flash",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1:8b": "meta-llama/Llama-3.1-8B-Instruct",
}

_HF_URL_PREFIXES = (
    "https://huggingface.co/",
    "http://huggingface.co/",
    "huggingface.co/",
    "hf.co/",
)

_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024

_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


@dataclass(slots=True)
class CheckpointSpec:
    """Baked-in checkpoint metadata inspected without loading weight payloads."""

    checkpoint_format: str = "bf16"
    is_prequantized: bool = False
    total_weight_bytes: int | None = None
    quantized_bytes: int | None = None
    experts_mate_bytes: int = 0
    engram_ngq2_bytes: int = 0
    avg_bpw: float | None = None
    bit_histogram: dict[str, int] = field(default_factory=dict)
    by_role: dict[str, Any] = field(default_factory=dict)
    quant_profile: str = ""
    has_mate_index: bool = False
    mate_checkpoint_file: str | None = None
    quantized_layers: int = 0
    extra_tensors: int = 0
    total_params: int = 0
    model_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ResolvedModelTarget:
    """Canonical model target and inspected metadata returned by resolve_model_target."""

    raw_spec: str
    canonical_target: str
    source_kind: str
    local_path: Path | None = None
    config_dict: dict[str, Any] | None = None
    checkpoint: CheckpointSpec = field(default_factory=CheckpointSpec)
    from_alias: bool = False


def _env_truthy(name: str) -> bool:
    val = os.environ.get(name, "").strip().lower()
    return val in ("1", "true", "yes", "on")


def is_offline_mode(offline: bool = False) -> bool:
    """Return True when offline mode is requested via flag or environment."""
    return bool(offline or _env_truthy("HF_HUB_OFFLINE") or _env_truthy("MATE_OFFLINE"))


def normalize_model_spec(raw: str | Path) -> str:
    """Strip hf.co/ and huggingface.co/ prefixes once at the CLI boundary."""
    text = str(raw).strip()
    low = text.lower()
    for prefix in _HF_URL_PREFIXES:
        if low.startswith(prefix):
            text = text[len(prefix) :]
            break
    if text != "/" and text.endswith("/") and not Path(text).expanduser().exists():
        text = text.rstrip("/")
    return text


def _is_explicit_local_path(raw: str) -> bool:
    return (
        raw.startswith(("/", "./", "../", "~", "\\", ".\\", "..\\"))
        or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha())
    )


def read_safetensors_header_local(path: str | Path) -> dict[str, Any]:
    """Read only the 8-byte length prefix and JSON header of a local safetensors file."""
    p = Path(path)
    with p.open("rb") as f:
        len_buf = f.read(8)
        if len(len_buf) < 8:
            raise ValueError(f"truncated safetensors header in {p}")
        (header_len,) = struct.unpack("<Q", len_buf)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"invalid safetensors header length {header_len} in {p}")
        raw_header = f.read(header_len)
        if len(raw_header) < header_len:
            raise ValueError(f"truncated safetensors JSON header in {p}")
    return json.loads(raw_header.decode("utf-8"))


def _http_range_get(url: str, start: int, end: int, *, token: str | None, timeout: float) -> bytes:
    headers = {"Range": f"bytes={start}-{end}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = Request(url, headers=headers)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise GatedRepoError(
                f"Access denied ({exc.code}) for {url}. Run 'hf auth login' or set HF_TOKEN."
            ) from exc
        if exc.code == 404:
            raise ModelNotFoundError(f"Remote file not found (404): {url}") from exc
        raise ModelResolutionError(f"HTTP {exc.code} fetching {url}") from exc
    except URLError as exc:
        raise ModelResolutionError(f"Network error fetching {url}: {exc.reason}") from exc


def read_safetensors_header_remote(
    url: str,
    *,
    token: str | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Read a remote safetensors JSON header via two HTTP Range requests."""
    len_buf = _http_range_get(url, 0, 7, token=token, timeout=timeout)
    if len(len_buf) < 8:
        raise ValueError(f"truncated remote safetensors length prefix from {url}")
    (header_len,) = struct.unpack("<Q", len_buf[:8])
    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"invalid remote safetensors header length {header_len} from {url}")
    raw_header = _http_range_get(url, 8, 7 + header_len, token=token, timeout=timeout)
    if len(raw_header) < header_len:
        raise ValueError(f"truncated remote safetensors header from {url}")
    return json.loads(raw_header[:header_len].decode("utf-8"))


def _tensor_byte_size(entry: Any) -> int:
    if not isinstance(entry, dict):
        return 0
    offsets = entry.get("data_offsets")
    if isinstance(offsets, list) and len(offsets) == 2:
        return max(0, int(offsets[1]) - int(offsets[0]))
    return 0


def _shape_numel(shape: Any) -> int:
    if not isinstance(shape, list) or not shape:
        return 0
    prod = 1
    for dim in shape:
        prod *= int(dim)
    return prod


def inspect_safetensors_header(header: dict[str, Any], *, source: str = "") -> dict[str, Any]:
    """Compute layer counts, parameter counts, and compressed bytes from a header dict."""
    raw_meta = header.get("__metadata__")
    meta = raw_meta if isinstance(raw_meta, dict) else {}

    total_tensor_bytes = 0
    tensor_count = 0
    extra_tensors = 0
    raw_param_count = 0
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        tensor_count += 1
        total_tensor_bytes += _tensor_byte_size(entry)
        if key.startswith("__extra__."):
            extra_tensors += 1
        if isinstance(entry, dict):
            raw_param_count += _shape_numel(entry.get("shape"))

    fmt = str(meta.get("format", ""))
    is_mate = fmt.startswith("mate-") or "layers" in meta
    if is_mate:
        try:
            layers_meta = json.loads(meta.get("layers", "{}"))
        except Exception:
            layers_meta = {}
        try:
            model_meta = json.loads(meta.get("model", "{}"))
        except Exception:
            model_meta = {}

        compressed_bytes = 0
        total_params = 0
        bit_hist: dict[str, int] = {}
        by_role: dict[str, int] = {}
        for name, info in layers_meta.items():
            if not isinstance(info, dict):
                continue
            out_f = int(info.get("out_features", 0))
            in_f = int(info.get("in_features", 0))
            total_params += out_f * in_f
            # Mirror QuantizedMatrix.compressed_bytes exactly from header offsets.
            for suffix in (".packed", ".tile_scales", ".lut_i8", ".signs_in", ".svh"):
                compressed_bytes += _tensor_byte_size(header.get(f"{name}{suffix}"))
            if "bits" in info:
                b_key = str(int(info["bits"]))
                bit_hist[b_key] = bit_hist.get(b_key, 0) + 1
            role = str(info.get("role", "dense"))
            by_role[role] = by_role.get(role, 0) + 1

        if compressed_bytes == 0:
            compressed_bytes = total_tensor_bytes
        avg_bpw = (compressed_bytes * 8.0) / max(1, total_params)
        return {
            "checkpoint": source,
            "format": fmt or "mate-cptc-tqir-v1",
            "is_mate": True,
            "quantized_layers": len(layers_meta),
            "extra_tensors": extra_tensors,
            "total_params": total_params,
            "compressed_bytes": compressed_bytes,
            "compressed_mb": round(compressed_bytes / (1024 * 1024), 3),
            "avg_bpw": round(avg_bpw, 3),
            "model_meta": model_meta,
            "bit_histogram": bit_hist,
            "by_role": by_role,
            "total_tensor_bytes": total_tensor_bytes,
            "tensor_count": tensor_count,
        }

    avg_bpw = (total_tensor_bytes * 8.0) / max(1, raw_param_count)
    return {
        "checkpoint": source,
        "format": "safetensors",
        "is_mate": False,
        "quantized_layers": 0,
        "extra_tensors": 0,
        "total_params": raw_param_count,
        "compressed_bytes": total_tensor_bytes,
        "compressed_mb": round(total_tensor_bytes / (1024 * 1024), 3),
        "avg_bpw": round(avg_bpw, 3),
        "model_meta": meta,
        "bit_histogram": {},
        "by_role": {},
        "total_tensor_bytes": total_tensor_bytes,
        "tensor_count": tensor_count,
    }


def _read_gguf_string(f: Any) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    if n > 4 * 1024 * 1024:
        f.seek(n, os.SEEK_CUR)
        return ""
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_value(f: Any, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR_FMTS:
        fmt, size = _GGUF_SCALAR_FMTS[vtype]
        return struct.unpack(fmt, f.read(size))[0]
    if vtype == 8:
        return _read_gguf_string(f)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        # Skip large vocabulary arrays without allocating Python lists.
        if count > 256:
            if elem_type in _GGUF_SCALAR_FMTS:
                f.seek(count * _GGUF_SCALAR_FMTS[elem_type][1], os.SEEK_CUR)
            elif elem_type == 8:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", f.read(8))
                    f.seek(slen, os.SEEK_CUR)
            else:
                for _ in range(count):
                    _read_gguf_value(f, elem_type)
            return None
        return [_read_gguf_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"unsupported GGUF metadata type {vtype}")


def read_gguf_header_local(path: str | Path) -> dict[str, Any]:
    """Read GGUF KV metadata header without reading tensor data."""
    p = Path(path)
    with p.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {p}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        kv: dict[str, Any] = {
            "_gguf_version": version,
            "_tensor_count": tensor_count,
        }
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _read_gguf_value(f, vtype)
            if val is not None:
                kv[key] = val
    return kv


def _gguf_kv_to_config_dict(kv: dict[str, Any]) -> dict[str, Any]:
    arch = str(kv.get("general.architecture", "llama"))
    hidden = int(kv.get(f"{arch}.embedding_length", 4096))
    n_heads = int(kv.get(f"{arch}.attention.head_count", 32))
    n_kv = int(kv.get(f"{arch}.attention.head_count_kv", n_heads))
    head_dim = int(kv.get(f"{arch}.attention.key_length", hidden // max(1, n_heads)))
    cfg: dict[str, Any] = {
        "model_type": arch,
        "num_hidden_layers": int(kv.get(f"{arch}.block_count", 32)),
        "hidden_size": hidden,
        "intermediate_size": int(kv.get(f"{arch}.feed_forward_length", hidden * 3)),
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": int(kv.get(f"{arch}.vocab_size", 32000)),
        "max_position_embeddings": int(kv.get(f"{arch}.context_length", 8192)),
    }
    if f"{arch}.expert_count" in kv:
        cfg["num_experts"] = int(kv[f"{arch}.expert_count"])
    if f"{arch}.expert_used_count" in kv:
        cfg["num_experts_per_tok"] = int(kv[f"{arch}.expert_used_count"])
    return cfg


def _detect_config_quant_format(cfg: dict[str, Any] | None) -> tuple[str, bool]:
    if not isinstance(cfg, dict):
        return ("bf16", False)
    qcfg = cfg.get("quantization_config") or cfg.get("quantization")
    if not isinstance(qcfg, dict):
        return ("bf16", False)
    method = str(qcfg.get("quant_method") or qcfg.get("format") or "").lower()
    if "mate" in method or "cptc" in method:
        return ("mate_single", True)
    if "nvfp4" in method or "modelopt" in method:
        return ("native_nvfp4", False)
    if "mxfp4" in method:
        return ("native_mxfp4", False)
    if "fp8" in method:
        return ("native_fp8", False)
    if "awq" in method:
        return ("awq", True)
    if "gptq" in method:
        return ("gptq", True)
    if "bits" in qcfg and "group_size" in qcfg:
        return ("mlx", True)
    return ("bf16", False)


def _spec_from_mate_index(index_data: dict[str, Any], *, index_name: str = "mate_index.json") -> CheckpointSpec:
    stats = index_data.get("stats") if isinstance(index_data.get("stats"), dict) else {}
    q_bytes = int(stats.get("quantized_bytes", 0))
    exp_bytes = int(stats.get("experts_mate_bytes", 0))
    eng_bytes = int(stats.get("engram_ngq2_bytes", 0))
    total_bytes = q_bytes + exp_bytes + eng_bytes
    orig_bytes = int(stats.get("original_bytes", 0))
    est_params = orig_bytes // 2 if orig_bytes > 0 else 0
    avg_bpw = (total_bytes * 8.0) / est_params if est_params > 0 and total_bytes > 0 else None
    bit_hist = stats.get("bit_histogram") if isinstance(stats.get("bit_histogram"), dict) else {}
    by_role = stats.get("by_role") if isinstance(stats.get("by_role"), dict) else {}
    return CheckpointSpec(
        checkpoint_format="mate_sharded",
        is_prequantized=True,
        total_weight_bytes=total_bytes if total_bytes > 0 else None,
        quantized_bytes=q_bytes if q_bytes > 0 else None,
        experts_mate_bytes=exp_bytes,
        engram_ngq2_bytes=eng_bytes,
        avg_bpw=avg_bpw,
        bit_histogram={str(k): int(v) for k, v in bit_hist.items()},
        by_role=dict(by_role),
        quant_profile=str(index_data.get("profile", "")),
        has_mate_index=True,
        mate_checkpoint_file=index_name,
        quantized_layers=int(stats.get("layers_quantized", 0)),
        total_params=est_params,
        model_meta={
            "format": index_data.get("format", "mate-stream-v1"),
            "profile": index_data.get("profile", ""),
            "architecture": index_data.get("architecture", ""),
        },
    )


def _spec_from_safetensors_summary(info: dict[str, Any], *, filename: str) -> CheckpointSpec:
    is_mate = bool(info.get("is_mate"))
    total_bytes = int(info.get("total_tensor_bytes") or info.get("compressed_bytes") or 0)
    return CheckpointSpec(
        checkpoint_format="mate_single" if is_mate else "safetensors",
        is_prequantized=is_mate,
        total_weight_bytes=total_bytes if total_bytes > 0 else None,
        quantized_bytes=int(info.get("compressed_bytes") or 0) if is_mate else None,
        avg_bpw=float(info["avg_bpw"]) if info.get("avg_bpw") else None,
        bit_histogram=dict(info.get("bit_histogram") or {}),
        by_role=dict(info.get("by_role") or {}),
        mate_checkpoint_file=filename if is_mate else None,
        quantized_layers=int(info.get("quantized_layers") or 0),
        extra_tensors=int(info.get("extra_tensors") or 0),
        total_params=int(info.get("total_params") or 0),
        model_meta=dict(info.get("model_meta") or {}),
    )


def _load_json_if_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def inspect_local_checkpoint(path: str | Path) -> tuple[dict[str, Any] | None, CheckpointSpec]:
    """Inspect a local directory or file without loading tensor weights."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"model path does not exist: {p}")

    if p.is_dir():
        cfg = _load_json_if_file(p / "config.json")
        mate_idx = _load_json_if_file(p / "mate_index.json")
        if mate_idx is not None:
            return cfg, _spec_from_mate_index(mate_idx)

        mate_files = sorted(f for f in p.glob("*.mate.safetensors") if f.is_file())
        if mate_files:
            chosen = p / "model.mate.safetensors" if (p / "model.mate.safetensors").is_file() else mate_files[0]
            header = read_safetensors_header_local(chosen)
            info = inspect_safetensors_header(header, source=str(chosen))
            spec = _spec_from_safetensors_summary(info, filename=chosen.name)
            spec.checkpoint_format = "mate_single"
            spec.is_prequantized = True
            return cfg, spec

        sf_files = sorted(f for f in p.glob("*.safetensors") if f.is_file())
        if sf_files:
            first_header = read_safetensors_header_local(sf_files[0])
            first_info = inspect_safetensors_header(first_header, source=str(sf_files[0]))
            if first_info["is_mate"] and len(sf_files) == 1:
                return cfg, _spec_from_safetensors_summary(first_info, filename=sf_files[0].name)

            idx_data = _load_json_if_file(p / "model.safetensors.index.json")
            total_bytes = 0
            if idx_data and isinstance(idx_data.get("metadata"), dict) and idx_data["metadata"].get("total_size"):
                total_bytes = int(idx_data["metadata"]["total_size"])
            else:
                for sf in sf_files:
                    h = first_header if sf == sf_files[0] else read_safetensors_header_local(sf)
                    total_bytes += inspect_safetensors_header(h)["total_tensor_bytes"]

            q_fmt, is_preq = _detect_config_quant_format(cfg)
            return cfg, CheckpointSpec(
                checkpoint_format=q_fmt if is_preq else "safetensors",
                is_prequantized=is_preq,
                total_weight_bytes=total_bytes if total_bytes > 0 else None,
            )

        ggufs = sorted(f for f in p.glob("*.gguf") if f.is_file())
        if ggufs:
            kv = read_gguf_header_local(ggufs[0])
            gguf_cfg = cfg if cfg is not None else _gguf_kv_to_config_dict(kv)
            total_bytes = sum(g.stat().st_size for g in ggufs)
            return gguf_cfg, CheckpointSpec(
                checkpoint_format="gguf",
                is_prequantized=True,
                total_weight_bytes=total_bytes,
                model_meta={k: v for k, v in kv.items() if not k.startswith("_")},
            )

        if cfg is not None:
            idx_data = _load_json_if_file(p / "model.safetensors.index.json")
            total_bytes = 0
            if idx_data and isinstance(idx_data.get("metadata"), dict) and idx_data["metadata"].get("total_size"):
                total_bytes = int(idx_data["metadata"]["total_size"])
            q_fmt, is_preq = _detect_config_quant_format(cfg)
            return cfg, CheckpointSpec(
                checkpoint_format=q_fmt,
                is_prequantized=is_preq,
                total_weight_bytes=total_bytes if total_bytes > 0 else None,
            )

        raise FileNotFoundError(f"no config.json, mate_index.json, safetensors, or gguf found at {p}")

    suffix = p.suffix.lower()
    if suffix == ".safetensors":
        header = read_safetensors_header_local(p)
        info = inspect_safetensors_header(header, source=str(p))
        cfg = _load_json_if_file(p.parent / "config.json")
        spec = _spec_from_safetensors_summary(info, filename=p.name)
        if not spec.is_prequantized and p.name.endswith(".mate.safetensors"):
            spec.checkpoint_format = "mate_single"
            spec.is_prequantized = True
        return cfg, spec

    if suffix == ".gguf":
        kv = read_gguf_header_local(p)
        cfg = _load_json_if_file(p.parent / "config.json") or _gguf_kv_to_config_dict(kv)
        return cfg, CheckpointSpec(
            checkpoint_format="gguf",
            is_prequantized=True,
            total_weight_bytes=p.stat().st_size,
            model_meta={k: v for k, v in kv.items() if not k.startswith("_")},
        )

    if suffix == ".json":
        data = _load_json_if_file(p)
        if data is None:
            raise FileNotFoundError(f"invalid JSON file: {p}")
        if p.name == "mate_index.json" or str(data.get("format", "")).startswith("mate-"):
            cfg = _load_json_if_file(p.parent / "config.json")
            return cfg, _spec_from_mate_index(data, index_name=p.name)
        q_fmt, is_preq = _detect_config_quant_format(data)
        return data, CheckpointSpec(checkpoint_format=q_fmt, is_prequantized=is_preq)

    raise FileNotFoundError(f"unsupported model file format: {p}")


def _probe_hf_cache_dir(repo_id: str) -> Path | None:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None

    for fname in (
        "mate_index.json",
        "model.mate.safetensors",
        "config.json",
        "model.safetensors.index.json",
    ):
        try:
            cached = try_to_load_from_cache(repo_id=repo_id, filename=fname)
        except Exception:
            cached = None
        if isinstance(cached, str) and Path(cached).exists():
            return Path(cached).parent
    return None


def _translate_hf_error(exc: Exception, repo_id: str) -> ModelResolutionError:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    msg = str(exc)
    if status in (401, 403) or "401" in msg or "403" in msg or "GatedRepo" in type(exc).__name__:
        return GatedRepoError(
            f"Access denied for '{repo_id}'. Run 'hf auth login' or set HF_TOKEN for gated/private repos."
        )
    if status == 404 or "404" in msg or "RepositoryNotFound" in type(exc).__name__:
        return ModelNotFoundError(f"Hugging Face repository not found: '{repo_id}'")
    return ModelResolutionError(f"Failed to fetch metadata for '{repo_id}': {exc}")


def _fetch_hf_online_metadata(repo_id: str) -> tuple[dict[str, Any] | None, CheckpointSpec]:
    try:
        from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
        from huggingface_hub.utils import get_token
    except ImportError as exc:
        raise ModelResolutionError(
            "huggingface_hub is required to fetch remote model metadata (install mate-llm[hf])"
        ) from exc

    api = HfApi()
    try:
        info = api.model_info(repo_id=repo_id, files_metadata=True)
    except Exception as exc:
        raise _translate_hf_error(exc, repo_id) from exc

    siblings = getattr(info, "siblings", None) or []
    files_by_name: dict[str, int | None] = {}
    for sib in siblings:
        rname = getattr(sib, "rfilename", None)
        if rname:
            files_by_name[str(rname)] = getattr(sib, "size", None)

    cfg: dict[str, Any] | None = None
    if "config.json" in files_by_name:
        try:
            cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json"))
            cfg = _load_json_if_file(cfg_path)
        except Exception as exc:
            raise _translate_hf_error(exc, repo_id) from exc

    if "mate_index.json" in files_by_name:
        try:
            idx_path = Path(hf_hub_download(repo_id=repo_id, filename="mate_index.json"))
            idx_data = _load_json_if_file(idx_path)
            if idx_data is not None:
                return cfg, _spec_from_mate_index(idx_data)
        except Exception as exc:
            raise _translate_hf_error(exc, repo_id) from exc

    mate_files = sorted(name for name in files_by_name if name.endswith(".mate.safetensors"))
    if mate_files:
        chosen = "model.mate.safetensors" if "model.mate.safetensors" in files_by_name else mate_files[0]
        file_size = files_by_name.get(chosen)
        try:
            url = hf_hub_url(repo_id=repo_id, filename=chosen)
            header = read_safetensors_header_remote(url, token=get_token())
            summary = inspect_safetensors_header(header, source=f"{repo_id}/{chosen}")
            spec = _spec_from_safetensors_summary(summary, filename=chosen)
            spec.checkpoint_format = "mate_single"
            spec.is_prequantized = True
            if spec.total_weight_bytes is None and file_size:
                spec.total_weight_bytes = int(file_size)
            return cfg, spec
        except ModelResolutionError:
            raise
        except Exception:
            return cfg, CheckpointSpec(
                checkpoint_format="mate_single",
                is_prequantized=True,
                total_weight_bytes=int(file_size) if file_size else None,
                mate_checkpoint_file=chosen,
            )

    total_bytes: int | None = None
    if "model.safetensors.index.json" in files_by_name:
        try:
            idx_path = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json"))
            idx_data = _load_json_if_file(idx_path)
            if idx_data and isinstance(idx_data.get("metadata"), dict) and idx_data["metadata"].get("total_size"):
                total_bytes = int(idx_data["metadata"]["total_size"])
        except Exception:
            pass
    elif "model.safetensors" in files_by_name and files_by_name["model.safetensors"]:
        total_bytes = int(files_by_name["model.safetensors"])

    ggufs = sorted(name for name in files_by_name if name.endswith(".gguf"))
    if ggufs and cfg is None:
        gguf_bytes = sum(int(files_by_name[g] or 0) for g in ggufs)
        return None, CheckpointSpec(
            checkpoint_format="gguf",
            is_prequantized=True,
            total_weight_bytes=gguf_bytes if gguf_bytes > 0 else None,
        )

    q_fmt, is_preq = _detect_config_quant_format(cfg)
    return cfg, CheckpointSpec(
        checkpoint_format=q_fmt if is_preq else ("safetensors" if total_bytes else "bf16"),
        is_prequantized=is_preq,
        total_weight_bytes=total_bytes,
    )


def resolve_model_target(
    spec: str | Path,
    *,
    offline: bool = False,
) -> ResolvedModelTarget:
    """Resolve a model target strictly in 4 local-first stages.

    Stage 1: Local filesystem path (zero network).
    Stage 2: Local Hugging Face cache via local_files_only (zero network).
    Stage 3: Online Hugging Face Hub metadata-only fetch (respects offline flags).
    Stage 4: Bare shorthand aliases mapped into Stage 2 -> Stage 3.
    """
    raw_str = str(spec).strip()
    if not raw_str:
        raise ValueError("model specification must be non-empty")

    # Stage 1: local filesystem path.
    local = Path(raw_str).expanduser()
    if local.exists():
        cfg, ckpt = inspect_local_checkpoint(local)
        return ResolvedModelTarget(
            raw_spec=raw_str,
            canonical_target=str(local),
            source_kind="local_dir" if local.is_dir() else "local_file",
            local_path=local,
            config_dict=cfg,
            checkpoint=ckpt,
        )
    if _is_explicit_local_path(raw_str):
        raise FileNotFoundError(f"model path does not exist: {raw_str}")

    norm = normalize_model_spec(raw_str)
    from_alias = False
    repo_id = norm

    # Stage 4 mapping: bare shorthand names without '/' resolve to canonical repo IDs,
    # then flow through Stage 2 (local cache) -> Stage 3 (online metadata).
    if "/" not in norm:
        alias_key = norm.lower().replace("_", "-")
        mapped = SHORT_ALIASES.get(alias_key) or SHORT_ALIASES.get(norm.lower())
        if mapped is None:
            raise ModelNotFoundError(
                f"unknown model {raw_str!r}; pass a local path, Hugging Face repo ID (owner/repo), "
                f"or a known alias"
            )
        repo_id = mapped
        from_alias = True

    # Stage 2: local Hugging Face cache (100% offline, zero network).
    cached_dir = _probe_hf_cache_dir(repo_id)
    if cached_dir is not None:
        try:
            cfg, ckpt = inspect_local_checkpoint(cached_dir)
        except FileNotFoundError:
            cached_dir = None
        else:
            return ResolvedModelTarget(
                raw_spec=raw_str,
                canonical_target=repo_id,
                source_kind="hf_cache",
                local_path=cached_dir,
                config_dict=cfg,
                checkpoint=ckpt,
                from_alias=from_alias,
            )

    # Stage 3: online metadata-only fetch (strictly blocked in offline mode).
    if is_offline_mode(offline):
        raise OfflineCacheMissError(
            f"Model '{repo_id}' is not in the local Hugging Face cache and offline mode is enabled. "
            f"Run 'mate pull {repo_id}' when online or unset --offline / HF_HUB_OFFLINE."
        )

    cfg, ckpt = _fetch_hf_online_metadata(repo_id)
    return ResolvedModelTarget(
        raw_spec=raw_str,
        canonical_target=repo_id,
        source_kind="hf_online",
        local_path=None,
        config_dict=cfg,
        checkpoint=ckpt,
        from_alias=from_alias,
    )


def inspect_checkpoint_summary(spec: str | Path, *, offline: bool = False) -> dict[str, Any]:
    """Inspect a checkpoint or model repo header without loading weight tensors."""
    raw_str = str(spec).strip()
    local = Path(raw_str).expanduser()
    if local.is_file() and local.suffix.lower() == ".safetensors":
        header = read_safetensors_header_local(local)
        return inspect_safetensors_header(header, source=str(local))

    resolved = resolve_model_target(raw_str, offline=offline)
    ckpt = resolved.checkpoint
    if resolved.local_path is not None and resolved.local_path.is_dir():
        if ckpt.mate_checkpoint_file and ckpt.mate_checkpoint_file.endswith(".safetensors"):
            sf_path = resolved.local_path / ckpt.mate_checkpoint_file
            if sf_path.is_file():
                header = read_safetensors_header_local(sf_path)
                return inspect_safetensors_header(header, source=str(sf_path))

    total_bytes = ckpt.quantized_bytes or ckpt.total_weight_bytes or 0
    return {
        "checkpoint": resolved.canonical_target,
        "source_kind": resolved.source_kind,
        "format": ckpt.checkpoint_format,
        "is_prequantized": ckpt.is_prequantized,
        "quantized_layers": ckpt.quantized_layers,
        "extra_tensors": ckpt.extra_tensors,
        "total_params": ckpt.total_params,
        "compressed_bytes": total_bytes,
        "compressed_mb": round(total_bytes / (1024 * 1024), 3),
        "avg_bpw": round(ckpt.avg_bpw, 3) if ckpt.avg_bpw is not None else 0.0,
        "experts_mate_bytes": ckpt.experts_mate_bytes,
        "engram_ngq2_bytes": ckpt.engram_ngq2_bytes,
        "bit_histogram": ckpt.bit_histogram,
        "by_role": ckpt.by_role,
        "model_meta": ckpt.model_meta,
    }


__all__ = [
    "CheckpointSpec",
    "GatedRepoError",
    "ModelNotFoundError",
    "ModelResolutionError",
    "OfflineCacheMissError",
    "ResolvedModelTarget",
    "SHORT_ALIASES",
    "inspect_checkpoint_summary",
    "inspect_local_checkpoint",
    "inspect_safetensors_header",
    "is_offline_mode",
    "normalize_model_spec",
    "read_gguf_header_local",
    "read_safetensors_header_local",
    "read_safetensors_header_remote",
    "resolve_model_target",
]
