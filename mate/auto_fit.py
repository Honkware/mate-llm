"""Hardware-aware auto-fit planner for MATE models and CLI launch commands.

Estimates weights, KV cache, GDN/Mamba recurrent state, and runtime activation
overhead offline from a Hugging Face config.json or known model catalog entry,
then selects an OOM-safe weight mode, KV cache mode, context ceiling,
speculative decoding mode, execution backend, and 3-tier offload plan.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
from typing import Any


VALID_WEIGHT_MODES = (
    "prequantized_mate",
    "prequantized_native",
    "native_nvfp4",
    "cptc_4b",
    "cptc_3b",
    "cptc_2b",
    "cptc_offload_3tier",
)

VALID_KV_MODES = (
    "r4kv_4b",
    "r4kv_2b",
    "fp16",
)

VALID_SPEC_MODES = (
    "auto",
    "inkling_mtp",
    "native_mtp",
    "dflash",
    "suffix",
)

VALID_BACKENDS = (
    "fast",
    "cpu_mojo",
)

# R4KV effective bits per coordinate (key + value channels + block scales).
_KV_BITS_PER_COORD: dict[str, float] = {
    "fp16": 16.0,
    "r4kv_4b": 4.5,
    "r4kv_2b": 2.5,
}

# Effective bits per weight for CPTC-TQIR (includes 256-weight tile scales and signs).
_CPTC_EFF_BPW: dict[str, float] = {
    "cptc_4b": 4.15,
    "cptc_3b": 3.15,
    "cptc_2b": 2.15,
}

_NGQ2_ENGRAM_BPW = 2.10
_GIB = 1e9  # Decimal gigabytes match hardware specs and mate.stream_quant budgets.


def _parse_compute_cap(tag: str) -> tuple[int, int]:
    """Parse tags like 'sm_89', 'sm_120a', '12.0', or '89' into (major, minor)."""
    cleaned = tag.strip().lower()
    if not cleaned:
        return (0, 0)
    m = re.match(r"^(?:sm_|compute_)?(\d+)\.(\d+)[a-z]?$", cleaned)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.match(r"^(?:sm_|compute_)?(\d+)(\d)[a-z]?$", cleaned)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return (0, 0)


def _format_compute_cap(major: int, minor: int) -> str:
    if major <= 0:
        return ""
    suffix = "a" if (major >= 10 or (major == 9 and minor == 0)) else ""
    return f"sm_{major}{minor}{suffix}"


@dataclass(frozen=True)
class HardwareInfo:
    """Host GPU, RAM, CPU ISA, and storage snapshot used by plan_model_fit."""

    has_cuda: bool = False
    gpu_name: str = "CPU"
    gpu_count: int = 0
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    compute_capability: str = ""
    cc_major: int = 0
    cc_minor: int = 0
    ram_total_gb: float = 16.0
    ram_avail_gb: float = 0.0
    cpu_cores: int = 4
    cpu_isa: str = "generic"
    has_avx512: bool = False
    has_neon: bool = False
    nvme_free_gb: float = 200.0

    def __post_init__(self) -> None:
        major, minor = self.cc_major, self.cc_minor
        cc_str = self.compute_capability.strip()
        if major == 0 and cc_str:
            major, minor = _parse_compute_cap(cc_str)
            object.__setattr__(self, "cc_major", major)
            object.__setattr__(self, "cc_minor", minor)
        elif major > 0 and not cc_str:
            object.__setattr__(self, "compute_capability", _format_compute_cap(major, minor))

        if self.has_cuda:
            if self.gpu_count <= 0:
                object.__setattr__(self, "gpu_count", 1)
            if self.vram_free_gb <= 0.0 and self.vram_total_gb > 0.0:
                object.__setattr__(self, "vram_free_gb", float(self.vram_total_gb))
            if self.vram_total_gb <= 0.0 and self.vram_free_gb > 0.0:
                object.__setattr__(self, "vram_total_gb", float(self.vram_free_gb))
        else:
            object.__setattr__(self, "gpu_count", 0)
            object.__setattr__(self, "vram_total_gb", 0.0)
            object.__setattr__(self, "vram_free_gb", 0.0)

        if self.ram_avail_gb <= 0.0 and self.ram_total_gb > 0.0:
            # Leave OS headroom when caller only specifies total host RAM.
            object.__setattr__(self, "ram_avail_gb", round(self.ram_total_gb * 0.85, 3))

        isa_low = self.cpu_isa.strip().lower()
        if "avx512" in isa_low and not self.has_avx512:
            object.__setattr__(self, "has_avx512", True)
        if ("neon" in isa_low or "asimd" in isa_low) and not self.has_neon:
            object.__setattr__(self, "has_neon", True)
        if self.has_avx512 and isa_low in ("", "generic"):
            object.__setattr__(self, "cpu_isa", "avx512")
        elif self.has_neon and isa_low in ("", "generic"):
            object.__setattr__(self, "cpu_isa", "neon")

    @property
    def effective_vram_gb(self) -> float:
        if not self.has_cuda:
            return 0.0
        return self.vram_free_gb if self.vram_free_gb > 0.0 else self.vram_total_gb

    @property
    def supports_native_nvfp4(self) -> bool:
        return bool(self.has_cuda and self.cc_major >= 10)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_proc_meminfo_gb() -> tuple[float, float]:
    total_kb = 0
    avail_kb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
        except (OSError, ValueError):
            pass
    if total_kb > 0:
        total_gb = (total_kb * 1024.0) / _GIB
        avail_gb = (avail_kb * 1024.0) / _GIB if avail_kb > 0 else total_gb * 0.80
        return (round(total_gb, 2), round(avail_gb, 2))
    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if (
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
                and status.ullTotalPhys > 0
            ):
                total_gb = status.ullTotalPhys / _GIB
                avail_gb = status.ullAvailPhys / _GIB if status.ullAvailPhys > 0 else total_gb * 0.80
                return (round(total_gb, 2), round(avail_gb, 2))
        except (AttributeError, OSError, ValueError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        total_gb = (pages * page_sz) / _GIB
        return (round(total_gb, 2), round(total_gb * 0.80, 2))
    except (AttributeError, OSError, ValueError):
        return (16.0, 12.8)


def _detect_cpu_topology_and_isa() -> tuple[int, str, bool, bool]:
    phys_cores = 0
    sys_cpu = Path("/sys/devices/system/cpu")
    if sys_cpu.is_dir():
        pairs: set[tuple[str, str]] = set()
        for topo in sys_cpu.glob("cpu[0-9]*/topology"):
            core_file = topo / "core_id"
            pkg_file = topo / "physical_package_id"
            if core_file.is_file():
                try:
                    cid = core_file.read_text(encoding="ascii").strip()
                    pid = pkg_file.read_text(encoding="ascii").strip() if pkg_file.is_file() else "0"
                    pairs.add((pid, cid))
                except OSError:
                    continue
        phys_cores = len(pairs)
    if phys_cores <= 0:
        phys_cores = max(1, os.cpu_count() or 1)

    flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="ascii", errors="ignore").splitlines():
                low = line.lower()
                if low.startswith("flags") or low.startswith("features"):
                    _, _, rhs = low.partition(":")
                    flags.update(rhs.split())
                    break
        except OSError:
            pass

    machine = platform.machine().lower()
    has_avx512 = ("avx512f" in flags) or ("avx512_vnni" in flags)
    has_neon = ("asimd" in flags) or ("neon" in flags) or (machine in ("aarch64", "arm64"))

    if "avx512_vnni" in flags:
        isa = "avx512_vnni"
    elif "avx512f" in flags:
        isa = "avx512"
    elif "avx2" in flags:
        isa = "avx2"
    elif has_neon:
        isa = "neon"
    else:
        isa = "generic"

    return (phys_cores, isa, has_avx512, has_neon)


def detect_hardware(device_index: int = 0) -> HardwareInfo:
    """Probe local CUDA GPU, host RAM, CPU cores/ISA, and free NVMe disk."""
    ram_total_gb, ram_avail_gb = _read_proc_meminfo_gb()
    cpu_cores, cpu_isa, has_avx512, has_neon = _detect_cpu_topology_and_isa()

    nvme_free_gb = 200.0
    try:
        usage = shutil.disk_usage(Path.home())
        nvme_free_gb = round(usage.free / _GIB, 2)
    except OSError:
        pass

    has_cuda = False
    gpu_name = "CPU"
    gpu_count = 0
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    cc_major = 0
    cc_minor = 0

    try:
        import torch

        if torch.cuda.is_available():
            gpu_count = int(torch.cuda.device_count())
            if gpu_count > 0:
                idx = min(max(0, device_index), gpu_count - 1)
                has_cuda = True
                gpu_name = str(torch.cuda.get_device_name(idx))
                cc_major, cc_minor = torch.cuda.get_device_capability(idx)
                try:
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                    vram_free_gb = round(free_b / _GIB, 3)
                    vram_total_gb = round(total_b / _GIB, 3)
                except RuntimeError:
                    props = torch.cuda.get_device_properties(idx)
                    vram_total_gb = round(props.total_memory / _GIB, 3)
                    vram_free_gb = vram_total_gb
    except Exception:
        pass

    return HardwareInfo(
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        compute_capability=_format_compute_cap(cc_major, cc_minor),
        cc_major=cc_major,
        cc_minor=cc_minor,
        ram_total_gb=ram_total_gb,
        ram_avail_gb=ram_avail_gb,
        cpu_cores=cpu_cores,
        cpu_isa=cpu_isa,
        has_avx512=has_avx512,
        has_neon=has_neon,
        nvme_free_gb=nvme_free_gb,
    )


def apply_hardware_overrides(
    hw: HardwareInfo,
    *,
    vram_gb: float | None = None,
    ram_gb: float | None = None,
    compute_capability: str | None = None,
) -> HardwareInfo:
    """Return a copy of HardwareInfo with optional CLI VRAM/RAM/arch overrides."""
    has_cuda = hw.has_cuda
    gpu_name = hw.gpu_name
    gpu_count = hw.gpu_count
    vram_total = hw.vram_total_gb
    vram_free = hw.vram_free_gb
    cc_str = hw.compute_capability
    cc_major = hw.cc_major
    cc_minor = hw.cc_minor

    if vram_gb is not None:
        if vram_gb <= 0.0:
            has_cuda = False
            gpu_name = "CPU"
            gpu_count = 0
            vram_total = 0.0
            vram_free = 0.0
            cc_str = ""
            cc_major = 0
            cc_minor = 0
        else:
            has_cuda = True
            gpu_count = max(1, gpu_count)
            vram_total = float(vram_gb)
            vram_free = float(vram_gb)
            if not hw.has_cuda or gpu_name == "CPU":
                gpu_name = f"CUDA GPU ({vram_gb:g} GB)"
            if not cc_str and compute_capability is None:
                cc_str = "sm_89"
                cc_major, cc_minor = (8, 9)

    if compute_capability is not None:
        cc_str = compute_capability.strip()
        cc_major, cc_minor = _parse_compute_cap(cc_str)
        if has_cuda and cc_major >= 12 and "CUDA GPU" in gpu_name:
            gpu_name = f"Blackwell GPU ({vram_total:g} GB)"

    ram_total = hw.ram_total_gb
    ram_avail = hw.ram_avail_gb
    if ram_gb is not None:
        ram_total = max(1.0, float(ram_gb))
        ram_avail = round(ram_total * 0.85, 3)

    return HardwareInfo(
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        vram_total_gb=vram_total,
        vram_free_gb=vram_free,
        compute_capability=cc_str,
        cc_major=cc_major,
        cc_minor=cc_minor,
        ram_total_gb=ram_total,
        ram_avail_gb=ram_avail,
        cpu_cores=hw.cpu_cores,
        cpu_isa=hw.cpu_isa,
        has_avx512=hw.has_avx512,
        has_neon=hw.has_neon,
        nvme_free_gb=hw.nvme_free_gb,
    )


@dataclass(frozen=True)
class ModelInfo:
    """Architectural parameters and parameter counts for memory estimation."""

    name: str
    arch_family: str
    model_type: str = ""
    num_layers: int = 32
    num_attn_layers: int = 32
    num_gdn_layers: int = 0
    num_loops: int = 1
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_attention_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    max_position_embeddings: int = 32768
    is_moe: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    expert_in_dim: int = 0
    shared_experts_per_layer: int = 0
    dense_params: int = 0
    routed_expert_params: int = 0
    embed_head_params: int = 0
    engram_params: int = 0
    drafter_params: int = 0
    total_params: int = 0
    active_params: int = 0
    gdn_num_key_heads: int = 0
    gdn_num_value_heads: int = 0
    gdn_key_head_dim: int = 0
    gdn_value_head_dim: int = 0
    gdn_conv_kernel: int = 4
    native_format: str = "bf16"
    has_native_mtp: bool = False
    has_dflash_drafter: bool = False
    dflash_draft_repo: str = ""
    tie_word_embeddings: bool = False
    source_hint: str = ""
    is_prequantized: bool = False
    checkpoint_format: str = "bf16"
    baked_weight_bytes: int | None = None
    baked_experts_bytes: int = 0
    baked_engram_bytes: int = 0
    baked_avg_bpw: float | None = None
    baked_quant_profile: str = ""
    canonical_target: str = ""

    @property
    def logical_attn_layers(self) -> int:
        return max(1, self.num_attn_layers * max(1, self.num_loops))

    @property
    def total_params_b(self) -> float:
        return self.total_params / 1e9

    @property
    def active_params_b(self) -> float:
        return self.active_params / 1e9

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_model_from_hf_config(
    config_dict: dict[str, Any],
    *,
    name: str | None = None,
) -> ModelInfo:
    """Derive a ModelInfo offline from any Hugging Face config.json dictionary."""
    if not isinstance(config_dict, dict):
        raise ValueError("config_dict must be a dictionary")

    text_cfg = config_dict.get("text_config")
    cfg = text_cfg if isinstance(text_cfg, dict) else config_dict

    model_type = str(cfg.get("model_type") or config_dict.get("model_type") or "").lower()
    archs = config_dict.get("architectures") or cfg.get("architectures") or []
    arch_str = " ".join(str(a) for a in archs).lower() if isinstance(archs, list) else str(archs).lower()
    inferred_name = name or str(
        config_dict.get("_name_or_path")
        or cfg.get("_name_or_path")
        or (archs[0] if isinstance(archs, list) and archs else model_type)
        or "custom-model"
    )

    num_layers = int(cfg.get("num_hidden_layers", cfg.get("n_layer", 32)) or 32)
    hidden_size = int(cfg.get("hidden_size", cfg.get("n_embd", 4096)) or 4096)
    intermediate_size = int(cfg.get("intermediate_size", cfg.get("n_inner", hidden_size * 4)) or (hidden_size * 4))
    num_attention_heads = int(
        cfg.get("num_attention_heads", cfg.get("n_head", max(1, hidden_size // 128))) or max(1, hidden_size // 128)
    )
    num_kv_heads = int(cfg.get("num_key_value_heads", num_attention_heads) or num_attention_heads)
    head_dim = int(cfg.get("head_dim", hidden_size // max(1, num_attention_heads)) or max(1, hidden_size // max(1, num_attention_heads)))
    vocab_size = int(cfg.get("vocab_size", 151936) or 151936)
    max_pos = int(cfg.get("max_position_embeddings", cfg.get("max_seq_len", 32768)) or 32768)
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", config_dict.get("tie_word_embeddings", False)))

    loop_cfg = cfg.get("loop_config") if isinstance(cfg.get("loop_config"), dict) else {}
    raw_loops = int(
        cfg.get("num_loops")
        or cfg.get("num_passes")
        or cfg.get("num_recurrent_steps")
        or loop_cfg.get("num_loops")
        or loop_cfg.get("num_passes")
        or 1
    )
    if (
        raw_loops > 1
        and "core_start" in loop_cfg
        and "core_end" in loop_cfg
        and num_layers > 0
    ):
        core_layers = max(0, int(loop_cfg["core_end"]) - int(loop_cfg["core_start"]))
        logical_total = (num_layers - core_layers) + core_layers * raw_loops
        num_loops = max(1, int(round(logical_total / float(num_layers))))
    else:
        num_loops = max(1, raw_loops)

    # Split full-attention vs GDN/Mamba/linear-attention layers.
    layer_types = cfg.get("layer_types")
    num_gdn_layers = 0
    num_attn_layers = num_layers
    if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        lin_tokens = ("linear", "gdn", "deltanet", "mamba", "ssm", "recurrent")
        num_gdn_layers = sum(1 for lt in layer_types if any(tok in str(lt).lower() for tok in lin_tokens))
        num_attn_layers = max(0, len(layer_types) - num_gdn_layers)
    elif cfg.get("num_linear_layers") is not None:
        num_gdn_layers = int(cfg["num_linear_layers"])
        num_attn_layers = max(0, num_layers - num_gdn_layers)
    elif cfg.get("num_mamba_layers") is not None:
        num_gdn_layers = int(cfg["num_mamba_layers"])
        num_attn_layers = max(0, num_layers - num_gdn_layers)
    elif cfg.get("full_attention_interval") and int(cfg["full_attention_interval"]) > 1:
        has_gdn_hint = (
            cfg.get("linear_num_key_heads") is not None
            or cfg.get("linear_num_value_heads") is not None
            or "next" in model_type
            or "gdn" in model_type
            or "qwen3_5" in model_type
            or "qwen3_8" in model_type
            or "hybrid" in model_type
        )
        if has_gdn_hint:
            interval = int(cfg["full_attention_interval"])
            num_attn_layers = max(1, num_layers // interval)
            num_gdn_layers = max(0, num_layers - num_attn_layers)

    gdn_k_heads = int(cfg.get("linear_num_key_heads", 16 if num_gdn_layers > 0 else 0) or 0)
    gdn_v_heads = int(cfg.get("linear_num_value_heads", 32 if num_gdn_layers > 0 else 0) or 0)
    gdn_k_dim = int(cfg.get("linear_key_head_dim", 128 if num_gdn_layers > 0 else 0) or 0)
    gdn_v_dim = int(cfg.get("linear_value_head_dim", 128 if num_gdn_layers > 0 else 0) or 0)
    gdn_conv = int(cfg.get("linear_conv_kernel_dim", 4) or 4)
    if num_gdn_layers > 0:
        if gdn_k_heads <= 0:
            gdn_k_heads = max(1, num_kv_heads * 2)
        if gdn_v_heads <= 0:
            gdn_v_heads = max(gdn_k_heads, num_attention_heads)
        if gdn_k_dim <= 0:
            gdn_k_dim = 128
        if gdn_v_dim <= 0:
            gdn_v_dim = 128

    num_experts = int(
        cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or 0
    )
    num_experts_per_tok = int(
        cfg.get("num_experts_per_tok")
        or cfg.get("num_selected_experts")
        or cfg.get("top_k")
        or (min(8, num_experts) if num_experts > 1 else 0)
    )
    is_moe = num_experts > 1
    moe_inter = int(
        cfg.get("moe_intermediate_size")
        or cfg.get("expert_intermediate_size")
        or intermediate_size
    ) if is_moe else 0
    expert_in_dim = int(
        cfg.get("moe_latent_size")
        or cfg.get("expert_in_dim")
        or cfg.get("routed_expert_hidden_size")
        or hidden_size
    ) if is_moe else 0
    shared_experts = int(
        cfg.get("n_shared_experts")
        or cfg.get("num_shared_experts")
        or (1 if cfg.get("shared_expert_intermediate_size") else 0)
    ) if is_moe else 0
    shared_inter = int(cfg.get("shared_expert_intermediate_size") or moe_inter) if shared_experts > 0 else 0

    first_dense = int(cfg.get("first_k_dense_replace", 0) or 0)
    sparse_step = max(1, int(cfg.get("decoder_sparse_step", 1) or 1))
    mlp_types = cfg.get("mlp_layer_types")
    if is_moe and isinstance(mlp_types, (list, tuple)) and mlp_types:
        num_moe_layers = sum(1 for t in mlp_types if str(t).lower() != "dense")
    else:
        num_moe_layers = max(0, num_layers - first_dense) // sparse_step if is_moe else 0
    num_dense_mlp_layers = max(0, num_layers - num_moe_layers)

    # Attention + GDN projection parameters.
    q_dim = num_attention_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    attn_layer_params = (
        hidden_size * q_dim
        + 2 * hidden_size * kv_dim
        + q_dim * hidden_size
    )
    gdn_k_total = gdn_k_heads * gdn_k_dim
    gdn_v_total = gdn_v_heads * gdn_v_dim
    gdn_layer_params = (
        hidden_size * (2 * gdn_v_total + 2 * gdn_k_total)
        + gdn_v_total * hidden_size
        + hidden_size * gdn_v_total
    ) if num_gdn_layers > 0 else 0

    dense_mlp_params = num_dense_mlp_layers * 3 * hidden_size * intermediate_size
    shared_exp_params = num_moe_layers * shared_experts * 3 * hidden_size * shared_inter
    router_and_latent_params = 0
    if is_moe:
        router_and_latent_params += num_moe_layers * hidden_size * num_experts
        if expert_in_dim != hidden_size:
            router_and_latent_params += num_moe_layers * 2 * hidden_size * expert_in_dim
    norm_params = num_layers * 4 * hidden_size

    dense_params = (
        num_attn_layers * attn_layer_params
        + num_gdn_layers * gdn_layer_params
        + dense_mlp_params
        + shared_exp_params
        + router_and_latent_params
        + norm_params
    )
    routed_expert_params = num_moe_layers * num_experts * 3 * expert_in_dim * moe_inter if is_moe else 0
    embed_head_params = vocab_size * hidden_size * (1 if tie_word_embeddings else 2)

    engram_params = int(cfg.get("engram_params", 0) or 0)
    if engram_params <= 0:
        raw_eng_vocab = cfg.get("engram_vocab_size") or cfg.get("ple_vocab_size") or 0
        eng_vocab = sum(int(x) for x in raw_eng_vocab) if isinstance(raw_eng_vocab, (list, tuple)) else int(raw_eng_vocab)
        raw_eng_dim = cfg.get("engram_dim") or cfg.get("ple_dim") or cfg.get("engram_n_embed_per_ngram") or 0
        eng_dim = int(raw_eng_dim[0]) if isinstance(raw_eng_dim, (list, tuple)) and raw_eng_dim else int(raw_eng_dim or 0)
        eng_layers = cfg.get("engram_layer_ids")
        eng_mult = len(eng_layers) if isinstance(eng_layers, (list, tuple)) and eng_layers else 1
        if eng_vocab > 0 and eng_dim > 0:
            engram_params = eng_vocab * eng_dim * eng_mult

    qcfg = config_dict.get("quantization_config") or cfg.get("quantization_config") or {}
    qstr = json.dumps(qcfg, sort_keys=True).lower() if isinstance(qcfg, dict) and qcfg else ""
    if "nvfp4" in qstr and "mxfp8" in qstr:
        native_format = "nvfp4_mxfp8"
    elif "nvfp4" in qstr or "fp4" in qstr:
        native_format = "nvfp4"
    elif "mxfp4" in qstr:
        native_format = "mxfp4"
    elif "fp8" in qstr:
        native_format = "fp8"
    else:
        native_format = "bf16"

    is_inkling = num_loops > 1 or ("inkling" in model_type) or ("inkling" in arch_str) or ("inkling" in inferred_name.lower())
    has_native_mtp = bool(
        cfg.get("num_nextn_predict_layers", 0)
        or cfg.get("mtp_num_hidden_layers", 0)
        or cfg.get("has_mtp", False)
        or is_inkling
    )
    drafter_params = int(cfg.get("drafter_params", 0) or 0)
    if drafter_params <= 0 and is_inkling and has_native_mtp:
        drafter_params = 320_000_000

    total_params = dense_params + routed_expert_params + embed_head_params + engram_params + drafter_params
    active_routed = (
        (routed_expert_params * num_experts_per_tok) // max(1, num_experts)
        if is_moe
        else 0
    )
    active_params = dense_params + embed_head_params + active_routed

    if is_inkling and is_moe:
        arch_family = "inkling_loop_moe"
    elif is_moe and num_gdn_layers > 0:
        arch_family = "moe_hybrid"
    elif is_moe:
        arch_family = "moe"
    elif num_gdn_layers > 0:
        arch_family = "hybrid_gdn"
    elif "gemma4" in model_type:
        arch_family = "hybrid_attn"
    else:
        arch_family = "dense"

    dflash_repo = ""
    low_name = inferred_name.lower()
    if "qwen3-8b" in low_name or "qwen3_8b" in low_name:
        dflash_repo = "z-lab/Qwen3-8B-DFlash-b16"
    elif "qwen3-4b" in low_name or "qwen3_4b" in low_name:
        dflash_repo = "z-lab/Qwen3-4B-DFlash-b16"

    return ModelInfo(
        name=inferred_name,
        arch_family=arch_family,
        model_type=model_type,
        num_layers=num_layers,
        num_attn_layers=num_attn_layers,
        num_gdn_layers=num_gdn_layers,
        num_loops=num_loops,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        max_position_embeddings=max_pos,
        is_moe=is_moe,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_inter,
        expert_in_dim=expert_in_dim,
        shared_experts_per_layer=shared_experts,
        dense_params=dense_params,
        routed_expert_params=routed_expert_params,
        embed_head_params=embed_head_params,
        engram_params=engram_params,
        drafter_params=drafter_params,
        total_params=total_params,
        active_params=active_params,
        gdn_num_key_heads=gdn_k_heads,
        gdn_num_value_heads=gdn_v_heads,
        gdn_key_head_dim=gdn_k_dim,
        gdn_value_head_dim=gdn_v_dim,
        gdn_conv_kernel=gdn_conv,
        native_format=native_format,
        has_native_mtp=has_native_mtp,
        has_dflash_drafter=bool(dflash_repo),
        dflash_draft_repo=dflash_repo,
        tie_word_embeddings=tie_word_embeddings,
        source_hint="hf_config",
    )


def _build_builtin_catalog() -> dict[str, ModelInfo]:
    qwen3_8b = ModelInfo(
        name="Qwen3-8B",
        arch_family="dense",
        model_type="qwen3",
        num_layers=36,
        num_attn_layers=36,
        num_gdn_layers=0,
        num_loops=1,
        hidden_size=4096,
        intermediate_size=12288,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
        dense_params=6_945_767_424,
        routed_expert_params=0,
        embed_head_params=1_244_659_712,
        total_params=8_190_427_136,
        active_params=8_190_427_136,
        native_format="bf16",
        has_native_mtp=False,
        has_dflash_drafter=True,
        dflash_draft_repo="z-lab/Qwen3-8B-DFlash-b16",
        source_hint="catalog",
    )

    qwen3_4b = ModelInfo(
        name="Qwen3-4B",
        arch_family="dense",
        model_type="qwen3",
        num_layers=36,
        num_attn_layers=36,
        num_gdn_layers=0,
        num_loops=1,
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
        dense_params=3_633_000_000,
        routed_expert_params=0,
        embed_head_params=388_956_160,
        total_params=4_021_956_160,
        active_params=4_021_956_160,
        native_format="bf16",
        has_native_mtp=False,
        has_dflash_drafter=True,
        dflash_draft_repo="z-lab/Qwen3-4B-DFlash-b16",
        tie_word_embeddings=True,
        source_hint="catalog",
    )

    qwen38_27b = ModelInfo(
        name="Qwen3.8-27B",
        arch_family="hybrid_gdn",
        model_type="qwen3_8_hybrid",
        num_layers=64,
        num_attn_layers=16,
        num_gdn_layers=48,
        num_loops=1,
        hidden_size=5120,
        intermediate_size=17408,
        num_attention_heads=40,
        num_kv_heads=4,
        head_dim=256,
        vocab_size=248320,
        max_position_embeddings=262144,
        dense_params=24_400_000_000,
        routed_expert_params=0,
        embed_head_params=2_542_796_800,
        total_params=26_942_796_800,
        active_params=26_942_796_800,
        gdn_num_key_heads=16,
        gdn_num_value_heads=32,
        gdn_key_head_dim=128,
        gdn_value_head_dim=128,
        gdn_conv_kernel=4,
        native_format="bf16",
        has_native_mtp=False,
        has_dflash_drafter=False,
        dflash_draft_repo="",
        source_hint="catalog",
    )

    inkling_2_mini = ModelInfo(
        name="Inkling-2-Mini",
        arch_family="inkling_loop_moe",
        model_type="inkling2_loop",
        num_layers=24,
        num_attn_layers=24,
        num_gdn_layers=0,
        num_loops=2,
        hidden_size=2304,
        intermediate_size=1152,
        num_attention_heads=18,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=201024,
        max_position_embeddings=262144,
        is_moe=True,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=1152,
        expert_in_dim=2304,
        shared_experts_per_layer=0,
        dense_params=880_975_872,
        routed_expert_params=24_461_180_928,
        embed_head_params=926_318_592,
        engram_params=0,
        drafter_params=320_000_000,
        total_params=26_588_475_392,
        active_params=3_336_118_272,
        native_format="nvfp4_mxfp8",
        has_native_mtp=True,
        has_dflash_drafter=False,
        source_hint="catalog",
    )

    qwen38_flash_next = ModelInfo(
        name="Qwen3.8-Flash-Next",
        arch_family="moe_hybrid",
        model_type="qwen38_flash_next",
        num_layers=48,
        num_attn_layers=12,
        num_gdn_layers=36,
        num_loops=1,
        hidden_size=2560,
        intermediate_size=640,
        num_attention_heads=32,
        num_kv_heads=4,
        head_dim=256,
        vocab_size=248320,
        max_position_embeddings=262144,
        is_moe=True,
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=640,
        expert_in_dim=2560,
        shared_experts_per_layer=1,
        dense_params=2_650_000_000,
        routed_expert_params=120_795_955_200,
        embed_head_params=1_271_398_400,
        engram_params=51_200_000_000,
        drafter_params=0,
        total_params=175_917_353_600,
        active_params=6_280_694_400,
        gdn_num_key_heads=16,
        gdn_num_value_heads=32,
        gdn_key_head_dim=128,
        gdn_value_head_dim=128,
        gdn_conv_kernel=4,
        native_format="bf16",
        has_native_mtp=True,
        has_dflash_drafter=False,
        source_hint="catalog",
    )

    hy4_flash = ModelInfo(
        name="Hy4-Flash",
        arch_family="moe_hybrid",
        model_type="hy4_flash",
        num_layers=42,
        num_attn_layers=12,
        num_gdn_layers=30,
        num_loops=1,
        hidden_size=3072,
        intermediate_size=1536,
        num_attention_heads=24,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=128000,
        max_position_embeddings=262144,
        is_moe=True,
        num_experts=512,
        num_experts_per_tok=8,
        moe_intermediate_size=1536,
        expert_in_dim=1536,
        shared_experts_per_layer=1,
        dense_params=3_020_000_000,
        routed_expert_params=152_186_126_336,
        embed_head_params=786_432_000,
        engram_params=63_500_000_000,
        drafter_params=0,
        total_params=219_492_558_336,
        active_params=6_184_340_224,
        gdn_num_key_heads=16,
        gdn_num_value_heads=32,
        gdn_key_head_dim=128,
        gdn_value_head_dim=128,
        gdn_conv_kernel=4,
        native_format="bf16",
        has_native_mtp=False,
        has_dflash_drafter=False,
        source_hint="catalog",
    )

    llama31_8b = ModelInfo(
        name="Llama-3.1-8B",
        arch_family="dense",
        model_type="llama",
        num_layers=32,
        num_attn_layers=32,
        num_gdn_layers=0,
        num_loops=1,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        max_position_embeddings=131072,
        dense_params=6_980_000_000,
        routed_expert_params=0,
        embed_head_params=1_050_673_152,
        total_params=8_030_673_152,
        active_params=8_030_673_152,
        native_format="bf16",
        has_native_mtp=False,
        has_dflash_drafter=False,
        source_hint="catalog",
    )

    qwen3_14b = ModelInfo(
        name="Qwen3-14B",
        arch_family="dense",
        model_type="qwen3",
        num_layers=40,
        num_attn_layers=40,
        num_gdn_layers=0,
        num_loops=1,
        hidden_size=5120,
        intermediate_size=17408,
        num_attention_heads=40,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
        dense_params=13_210_000_000,
        routed_expert_params=0,
        embed_head_params=1_555_824_640,
        total_params=14_765_824_640,
        active_params=14_765_824_640,
        native_format="bf16",
        has_native_mtp=False,
        has_dflash_drafter=False,
        source_hint="catalog",
    )

    gemma4_12b = ModelInfo(
        name="gemma-4-12B-it",
        arch_family="hybrid_attn",
        model_type="gemma4",
        num_layers=48,
        num_attn_layers=10,
        num_gdn_layers=0,
        num_loops=1,
        hidden_size=3840,
        intermediate_size=15360,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=256,
        vocab_size=262144,
        max_position_embeddings=131072,
        dense_params=11_180_000_000,
        routed_expert_params=0,
        embed_head_params=1_006_632_960,
        total_params=12_186_632_960,
        active_params=12_186_632_960,
        native_format="bf16",
        has_native_mtp=False,
        has_dflash_drafter=False,
        source_hint="catalog",
    )

    return {
        "qwen3-8b": qwen3_8b,
        "qwen3-4b": qwen3_4b,
        "qwen3-14b": qwen3_14b,
        "gemma-4-12b-it": gemma4_12b,
        "qwen3.8-27b": qwen38_27b,
        "inkling-2-mini": inkling_2_mini,
        "qwen3.8-flash-next": qwen38_flash_next,
        "hy4-flash": hy4_flash,
        "llama-3.1-8b": llama31_8b,
    }


MODEL_CATALOG: dict[str, ModelInfo] = _build_builtin_catalog()

_MODEL_ALIASES: dict[str, str] = {
    "qwen3-8b": "qwen3-8b",
    "qwen3:8b": "qwen3-8b",
    "qwen3_8b": "qwen3-8b",
    "qwen3-4b": "qwen3-4b",
    "qwen3:4b": "qwen3-4b",
    "qwen3_4b": "qwen3-4b",
    "qwen3-14b": "qwen3-14b",
    "qwen3:14b": "qwen3-14b",
    "qwen3_14b": "qwen3-14b",
    "gemma-4-12b-it": "gemma-4-12b-it",
    "gemma-4-12b": "gemma-4-12b-it",
    "gemma4-12b": "gemma-4-12b-it",
    "gemma4:12b": "gemma-4-12b-it",
    "qwen3.8-27b": "qwen3.8-27b",
    "qwen3.8:27b": "qwen3.8-27b",
    "qwen38-27b": "qwen3.8-27b",
    "qwen3.5-27b": "qwen3.8-27b",
    "qwen3.5:27b": "qwen3.8-27b",
    "inkling-2-mini": "inkling-2-mini",
    "inkling2-mini": "inkling-2-mini",
    "inkling2:mini": "inkling-2-mini",
    "inkling": "inkling-2-mini",
    "qwen3.8-flash-next": "qwen3.8-flash-next",
    "qwen3.8:flash-next": "qwen3.8-flash-next",
    "qwen38-flash-next": "qwen3.8-flash-next",
    "flash-next": "qwen3.8-flash-next",
    "hy4-flash": "hy4-flash",
    "hy4:flash": "hy4-flash",
    "hy4_flash": "hy4-flash",
    "llama-3.1-8b": "llama-3.1-8b",
    "llama-3.1-8b-instruct": "llama-3.1-8b",
    "meta-llama-3.1-8b": "llama-3.1-8b",
    "meta-llama-3.1-8b-instruct": "llama-3.1-8b",
    "llama3.1:8b": "llama-3.1-8b",
}


def _normalize_model_key(raw: str) -> str:
    s = raw.strip().lower()
    if s.startswith("hf.co/"):
        s = s[len("hf.co/"):]
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return s.replace("_", "-")


def _catalog_lookup(raw_str: str) -> ModelInfo | None:
    norm = _normalize_model_key(raw_str)
    canonical = _MODEL_ALIASES.get(norm)
    if canonical is not None:
        return MODEL_CATALOG[canonical]
    stripped = re.sub(r"-(?:instruct|chat|it|bf16)$", "", norm)
    canonical = _MODEL_ALIASES.get(stripped)
    if canonical is not None:
        return MODEL_CATALOG[canonical]
    return None


def _model_info_from_resolved(resolved: Any) -> ModelInfo:
    from dataclasses import replace

    ckpt = resolved.checkpoint
    if resolved.source_kind in ("hf_cache", "hf_online"):
        label = resolved.canonical_target.rsplit("/", 1)[-1]
    elif resolved.local_path is not None:
        label = resolved.local_path.name if resolved.local_path.is_dir() else resolved.local_path.parent.name
        if not label or label in (".", "/"):
            label = resolved.local_path.name
    else:
        label = resolved.canonical_target

    if resolved.config_dict is not None:
        base = estimate_model_from_hf_config(resolved.config_dict, name=label or resolved.raw_spec)
    else:
        est_params = int(ckpt.total_params or 0)
        if est_params <= 0 and ckpt.total_weight_bytes:
            bpw = ckpt.avg_bpw or (3.5 if ckpt.is_prequantized else 16.0)
            est_params = int(round((ckpt.total_weight_bytes * 8.0) / max(1.0, bpw)))
        est_layers = max(1, ckpt.quantized_layers // 7) if ckpt.quantized_layers >= 7 else max(1, ckpt.quantized_layers or 32)
        base = ModelInfo(
            name=label or resolved.raw_spec,
            arch_family="dense",
            num_layers=est_layers,
            num_attn_layers=est_layers,
            dense_params=est_params,
            total_params=max(1, est_params),
            active_params=max(1, est_params),
            native_format=ckpt.checkpoint_format,
        )

    has_mtp_file = False
    if resolved.local_path is not None:
        lp = Path(resolved.local_path)
        repo_dir = lp if lp.is_dir() else lp.parent
        if repo_dir.is_dir():
            has_mtp_file = (repo_dir / "mtp_drafter.safetensors").is_file() or (
                repo_dir / "mtp.safetensors"
            ).is_file()

    return replace(
        base,
        has_native_mtp=bool(base.has_native_mtp or has_mtp_file),
        is_prequantized=bool(ckpt.is_prequantized),
        checkpoint_format=str(ckpt.checkpoint_format),
        baked_weight_bytes=ckpt.total_weight_bytes,
        baked_experts_bytes=int(ckpt.experts_mate_bytes),
        baked_engram_bytes=int(ckpt.engram_ngq2_bytes),
        baked_avg_bpw=ckpt.avg_bpw,
        baked_quant_profile=str(ckpt.quant_profile),
        canonical_target=str(resolved.canonical_target),
        source_hint=str(resolved.source_kind),
    )


def resolve_model_info(
    model_or_path: ModelInfo | dict[str, Any] | str | Path,
    *,
    offline: bool = False,
) -> ModelInfo:
    """Resolve a ModelInfo using 4-stage local-first resolution with offline alias fallback."""
    if isinstance(model_or_path, ModelInfo):
        return model_or_path
    if isinstance(model_or_path, dict):
        return estimate_model_from_hf_config(model_or_path)

    from dataclasses import replace
    from .model_resolver import (
        GatedRepoError,
        ModelNotFoundError,
        ModelResolutionError,
        OfflineCacheMissError,
        SHORT_ALIASES,
        _is_explicit_local_path,
        is_offline_mode,
        normalize_model_spec,
        resolve_model_target,
    )

    raw_str = str(model_or_path).strip()
    norm_spec = normalize_model_spec(raw_str)
    is_bare_alias = "/" not in norm_spec and not _is_explicit_local_path(raw_str)

    try:
        resolved = resolve_model_target(raw_str, offline=offline)
        return _model_info_from_resolved(resolved)
    except (FileNotFoundError, GatedRepoError):
        raise
    except OfflineCacheMissError:
        if is_bare_alias:
            cat = _catalog_lookup(raw_str)
            if cat is not None:
                alias_repo = SHORT_ALIASES.get(norm_spec.lower().replace("_", "-")) or norm_spec
                return replace(cat, canonical_target=alias_repo, source_hint="catalog_fallback")
        raise
    except (ModelNotFoundError, ModelResolutionError):
        # Never mask a pre-quantized MATE repo with a BF16 catalog entry.
        if not is_offline_mode(offline) and "-mate" not in raw_str.lower():
            cat = _catalog_lookup(raw_str)
            if cat is not None:
                canonical = (
                    norm_spec
                    if "/" in norm_spec
                    else (SHORT_ALIASES.get(norm_spec.lower().replace("_", "-")) or norm_spec)
                )
                return replace(cat, canonical_target=canonical, source_hint="catalog_fallback")
        raise


def estimate_kv_bytes_per_token(model: ModelInfo, kv_mode: str) -> float:
    """Estimate KV cache bytes per token across all logical full-attention layers."""
    if kv_mode not in _KV_BITS_PER_COORD:
        raise ValueError(f"unsupported kv_mode {kv_mode!r}; expected one of {VALID_KV_MODES}")
    bpc = _KV_BITS_PER_COORD[kv_mode]
    attn_layers = model.num_attn_layers * max(1, model.num_loops)
    coords_per_tok = attn_layers * 2 * model.num_kv_heads * model.head_dim
    return coords_per_tok * (bpc / 8.0)


def estimate_gdn_state_bytes(model: ModelInfo, *, fp8_state: bool = True, batch_size: int = 1) -> int:
    """Estimate constant recurrent state + causal conv1d bytes for GDN/Mamba layers."""
    if model.num_gdn_layers <= 0:
        return 0
    v_heads = max(1, model.gdn_num_value_heads or model.num_attention_heads)
    k_dim = max(1, model.gdn_key_head_dim or 128)
    v_dim = max(1, model.gdn_value_head_dim or 128)
    # H2-FP8 stores 1 byte per element + FP16 block scales (~1.015625 B/elem); FP32 uses 4 B/elem.
    bytes_per_elem = 1.015625 if fp8_state else 4.0
    state_bytes = int(round(batch_size * model.num_gdn_layers * v_heads * k_dim * v_dim * bytes_per_elem))
    conv_dim = (model.gdn_num_key_heads * k_dim) * 2 + (v_heads * v_dim)
    conv_bytes = batch_size * model.num_gdn_layers * conv_dim * max(1, model.gdn_conv_kernel) * 2
    return state_bytes + conv_bytes


def estimate_weight_bytes(model: ModelInfo, weight_mode: str) -> dict[str, int]:
    """Break down compressed weight bytes by component for a given weight mode."""
    if weight_mode not in VALID_WEIGHT_MODES:
        raise ValueError(f"unsupported weight_mode {weight_mode!r}")

    if weight_mode in ("prequantized_mate", "prequantized_native"):
        if model.baked_weight_bytes is not None and model.baked_weight_bytes > 0:
            total_bytes = int(model.baked_weight_bytes)
            engram_bytes = int(model.baked_engram_bytes)
            routed_bytes = int(model.baked_experts_bytes)
            if routed_bytes == 0 and model.is_moe and model.total_params > 0 and model.routed_expert_params > 0:
                routed_share = model.routed_expert_params / float(model.total_params)
                routed_bytes = int(round((total_bytes - engram_bytes) * routed_share))
            resident_backbone_bytes = max(0, total_bytes - routed_bytes - engram_bytes)
            return {
                "dense_bytes": resident_backbone_bytes,
                "routed_bytes": routed_bytes,
                "head_bytes": 0,
                "embed_bytes": 0,
                "drafter_bytes": 0,
                "engram_bytes": engram_bytes,
                "resident_backbone_bytes": resident_backbone_bytes,
                "total_bytes": total_bytes,
            }
        default_bpw = model.baked_avg_bpw or (
            4.15
            if weight_mode == "prequantized_mate"
            else (8.25 if model.checkpoint_format == "native_fp8" else 4.50)
        )
        total_bytes = int(round(max(1, model.total_params) * (default_bpw / 8.0)))
        routed_bytes = (
            int(round(model.routed_expert_params * (default_bpw / 8.0)))
            if model.is_moe and model.routed_expert_params > 0
            else 0
        )
        engram_bytes = int(round(model.engram_params * (_NGQ2_ENGRAM_BPW / 8.0))) if model.engram_params > 0 else 0
        resident_backbone_bytes = max(0, total_bytes - routed_bytes - engram_bytes)
        return {
            "dense_bytes": resident_backbone_bytes,
            "routed_bytes": routed_bytes,
            "head_bytes": 0,
            "embed_bytes": 0,
            "drafter_bytes": 0,
            "engram_bytes": engram_bytes,
            "resident_backbone_bytes": resident_backbone_bytes,
            "total_bytes": total_bytes,
        }

    embed_params = model.embed_head_params if model.tie_word_embeddings else (model.embed_head_params // 2)
    head_params = 0 if model.tie_word_embeddings else (model.embed_head_params - embed_params)

    engram_bytes = int(round(model.engram_params * (_NGQ2_ENGRAM_BPW / 8.0))) if model.engram_params > 0 else 0

    if weight_mode == "native_nvfp4":
        if model.native_format == "nvfp4_mxfp8" and model.num_layers >= 24:
            # L0-19 native NVFP4 (~4.5 bpw), L20-23 native MXFP8 (~8.25 bpw), BF16 dense/head/embed.
            fp4_frac = min(20, model.num_layers) / float(model.num_layers)
            fp8_frac = 1.0 - fp4_frac
            routed_bpw = fp4_frac * 4.50 + fp8_frac * 8.25
            routed_bytes = int(round(model.routed_expert_params * (routed_bpw / 8.0)))
            dense_bytes = model.dense_params * 2
            head_bytes = head_params * 2
            embed_bytes = embed_params * 2
            drafter_bytes = model.drafter_params * 2
        else:
            routed_bytes = int(round(model.routed_expert_params * (4.50 / 8.0)))
            dense_bytes = int(round(model.dense_params * (4.50 / 8.0)))
            head_bytes = head_params * 2
            embed_bytes = embed_params * 2
            drafter_bytes = model.drafter_params * 2
    elif weight_mode == "cptc_offload_3tier":
        # Keep dense/attn/shared/head high quality (4b), compress routed experts aggressively (~2.45 bpw mixed or 2.15 bpw).
        dense_bpw = _CPTC_EFF_BPW["cptc_4b"]
        routed_bpw = 2.45 if model.is_moe and model.routed_expert_params >= 80_000_000_000 else _CPTC_EFF_BPW["cptc_2b"]
        if model.is_moe:
            dense_bytes = int(round(model.dense_params * (dense_bpw / 8.0)))
            routed_bytes = int(round(model.routed_expert_params * (routed_bpw / 8.0)))
        else:
            dense_bytes = int(round(model.dense_params * (_CPTC_EFF_BPW["cptc_3b"] / 8.0)))
            routed_bytes = 0
        head_bytes = int(round(head_params * (_CPTC_EFF_BPW["cptc_4b"] / 8.0)))
        embed_bytes = int(round(embed_params * (8.0 / 8.0)))
        drafter_bytes = int(round(model.drafter_params * (8.0 / 8.0))) if model.drafter_params > 0 else 0
    else:
        bpw = _CPTC_EFF_BPW[weight_mode]
        if model.is_moe:
            # Keep small dense/attention/shared backbone at 4b CPTC while scaling routed experts.
            dense_bytes = int(round(model.dense_params * (_CPTC_EFF_BPW["cptc_4b"] / 8.0)))
            routed_bytes = int(round(model.routed_expert_params * (bpw / 8.0)))
        else:
            dense_bytes = int(round(model.dense_params * (bpw / 8.0)))
            routed_bytes = 0
        head_bytes = int(round(head_params * (_CPTC_EFF_BPW["cptc_4b"] / 8.0)))
        embed_bytes = int(round(embed_params * (8.0 / 8.0)))
        if model.drafter_params > 0:
            drafter_bytes = model.drafter_params * 2 if weight_mode in ("cptc_4b", "cptc_3b") else 0
        else:
            drafter_bytes = 0

    resident_backbone_bytes = dense_bytes + head_bytes + embed_bytes + drafter_bytes
    total_bytes = resident_backbone_bytes + routed_bytes + engram_bytes
    return {
        "dense_bytes": dense_bytes,
        "routed_bytes": routed_bytes,
        "head_bytes": head_bytes,
        "embed_bytes": embed_bytes,
        "drafter_bytes": drafter_bytes,
        "engram_bytes": engram_bytes,
        "resident_backbone_bytes": resident_backbone_bytes,
        "total_bytes": total_bytes,
    }


def _estimate_activations_gb(model: ModelInfo, *, has_cuda: bool, batch_size: int = 1) -> float:
    # Base CUDA context + CUDA Graph capture workspace + logits/scratch buffers.
    base = 0.55 if has_cuda else 0.35
    active_b = model.active_params_b
    scratch = 0.03 * active_b + (model.vocab_size * 4 * batch_size) / _GIB
    if model.num_gdn_layers > 0:
        scratch += 0.12
    if model.is_moe:
        scratch += 0.15
    return round(min(2.6, max(0.45, base + scratch)), 3)


def _select_quant_profile(model: ModelInfo, weight_mode: str) -> str:
    if model.is_prequantized:
        return model.baked_quant_profile or weight_mode
    low = model.name.lower()
    if "inkling" in low or model.arch_family == "inkling_loop_moe":
        if weight_mode == "native_nvfp4":
            return "inkling_pro6000_native"
        if weight_mode in ("cptc_3b", "cptc_4b"):
            return "inkling_l4_13gb"
        if weight_mode == "cptc_2b":
            return "inkling_l4_8gb"
        return "inkling_l4_8gb"
    if "hy4" in low and weight_mode == "cptc_3b":
        return "hy4_flash_3b_resident"
    if model.is_moe and weight_mode == "cptc_offload_3tier":
        return "mixed_234_moe"
    return weight_mode


def _select_spec_mode(
    model: ModelInfo,
    *,
    backend: str,
    weight_mode: str,
    free_margin_gb: float,
) -> tuple[str, str | None]:
    if backend == "cpu_mojo":
        return ("suffix", None)
    if model.arch_family == "inkling_loop_moe" or (model.has_native_mtp and "inkling" in model.name.lower()):
        if free_margin_gb >= 0.4:
            return ("inkling_mtp", None)
        return ("suffix", None)
    if weight_mode == "cptc_offload_3tier":
        return ("suffix", None)
    if model.has_native_mtp and free_margin_gb >= 0.4:
        return ("native_mtp", None)
    if model.has_dflash_drafter and free_margin_gb >= 1.5:
        return ("dflash", model.dflash_draft_repo or None)
    if free_margin_gb < 1.25:
        return ("suffix", None)
    return ("auto", None)


@dataclass(frozen=True)
class FitPlan:
    """Resolved hardware fit plan and memory budget produced by plan_model_fit."""

    model_name: str
    arch_family: str
    weight_mode: str
    kv_mode: str
    max_ctx: int
    spec_mode: str
    backend: str
    weights_gb: float
    kv_cache_gb: float
    gdn_state_gb: float
    activations_gb: float
    free_margin_gb: float
    offload_tier: str
    vram_hot_experts_pct: float
    ram_offload_gb: float
    nvme_offload_gb: float
    total_weight_gb: float
    kv_bytes_per_token: float
    avg_bpw: float
    quant_profile: str
    draft_model: str | None
    hardware: HardwareInfo
    notes: tuple[str, ...] = ()
    is_prequantized: bool = False
    canonical_target: str = ""

    def budget_dict(self) -> dict[str, Any]:
        return {
            "weights": round(self.weights_gb, 2),
            "kv_cache": round(self.kv_cache_gb, 2),
            "activations": round(self.activations_gb, 2),
            "free_margin": round(self.free_margin_gb, 2),
            "offload_tier": self.offload_tier,
        }

    def to_cli_flags(self) -> dict[str, Any]:
        quantize_bits: int | None
        if self.is_prequantized or self.weight_mode in (
            "native_nvfp4",
            "prequantized_mate",
            "prequantized_native",
        ):
            quantize_bits = None
        elif self.weight_mode == "cptc_4b":
            quantize_bits = 4
        elif self.weight_mode == "cptc_3b":
            quantize_bits = 3
        else:
            quantize_bits = 2

        if self.backend == "cpu_mojo":
            server_backend = "cpu"
            device = "cpu"
        elif self.arch_family in ("hybrid_gdn", "hybrid_attn", "inkling_loop_moe", "moe_hybrid", "moe"):
            server_backend = "hybrid"
            device = "cuda"
        else:
            server_backend = "fast"
            device = "cuda"

        use_isoquant_kv = self.kv_mode != "fp16"
        kv_backend = "r4kv" if use_isoquant_kv else "auto"
        speculative = "suffix" if self.spec_mode == "suffix" else "auto"

        return {
            "backend": server_backend,
            "device": device,
            "quantize_bits": quantize_bits,
            "use_isoquant_kv": use_isoquant_kv,
            "kv_backend": kv_backend,
            "max_seq_len": self.max_ctx,
            "speculative": speculative,
            "draft_model": self.draft_model,
            "weight_mode": self.weight_mode,
            "kv_mode": self.kv_mode,
            "spec_mode": self.spec_mode,
            "offload_tier": self.offload_tier,
            "quant_profile": self.quant_profile,
            "is_prequantized": self.is_prequantized,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "canonical_target": self.canonical_target or self.model_name,
            "arch_family": self.arch_family,
            "is_prequantized": self.is_prequantized,
            "weight_mode": self.weight_mode,
            "kv_mode": self.kv_mode,
            "max_ctx": self.max_ctx,
            "spec_mode": self.spec_mode,
            "backend": self.backend,
            "quant_profile": self.quant_profile,
            "draft_model": self.draft_model,
            "avg_bpw": round(self.avg_bpw, 2),
            "kv_bytes_per_token": round(self.kv_bytes_per_token, 1),
            "budget": self.budget_dict(),
            "details": {
                "weights_gb": round(self.weights_gb, 3),
                "total_weight_gb": round(self.total_weight_gb, 3),
                "kv_cache_gb": round(self.kv_cache_gb, 3),
                "gdn_state_gb": round(self.gdn_state_gb, 4),
                "activations_gb": round(self.activations_gb, 3),
                "free_margin_gb": round(self.free_margin_gb, 3),
                "offload_tier": self.offload_tier,
                "vram_hot_experts_pct": round(self.vram_hot_experts_pct, 1),
                "ram_offload_gb": round(self.ram_offload_gb, 3),
                "nvme_offload_gb": round(self.nvme_offload_gb, 3),
            },
            "hardware": self.hardware.to_dict(),
            "launch_flags": self.to_cli_flags(),
            "notes": list(self.notes),
        }

    def format_table(self) -> str:
        """Render a compact 1-screen plain-ASCII memory budget and launch plan."""
        hw = self.hardware
        if hw.has_cuda:
            cc_part = f" ({hw.compute_capability})" if hw.compute_capability else ""
            hw_line = (
                f"{hw.gpu_name}{cc_part} | VRAM {hw.effective_vram_gb:.1f}/{hw.vram_total_gb:.1f} GB "
                f"| RAM {hw.ram_avail_gb:.1f}/{hw.ram_total_gb:.1f} GB | CPU {hw.cpu_cores}c {hw.cpu_isa}"
            )
            pool_label = "VRAM"
        else:
            hw_line = (
                f"CPU-only | RAM {hw.ram_avail_gb:.1f}/{hw.ram_total_gb:.1f} GB "
                f"| CPU {hw.cpu_cores}c {hw.cpu_isa}"
            )
            pool_label = "RAM"

        headers = ["weights", "kv_cache", "activations", "free_margin", "offload_tier"]
        row = [
            f"{self.weights_gb:.2f} GB",
            f"{self.kv_cache_gb:.2f} GB",
            f"{self.activations_gb:.2f} GB",
            f"{self.free_margin_gb:.2f} GB",
            self.offload_tier,
        ]
        widths = [max(len(h), len(v)) for h, v in zip(headers, row)]
        hdr_line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"
        sep_line = "|-" + "-|-".join("-" * w for w in widths) + "-|"
        val_line = "| " + " | ".join(v.ljust(w) for v, w in zip(row, widths)) + " |"

        lines = [
            f"MATE Auto-Fit Plan: {self.model_name} [{self.arch_family}]",
            f"Hardware : {hw_line}",
            (
                f"Plan     : backend={self.backend}  weight_mode={self.weight_mode} "
                f"({self.avg_bpw:.2f} bpw)  kv_mode={self.kv_mode}  "
                f"max_ctx={self.max_ctx}  spec_mode={self.spec_mode}"
            ),
            f"Budget ({pool_label}):",
            hdr_line,
            sep_line,
            val_line,
        ]
        if self.offload_tier in ("ram_only", "ram_nvme"):
            lines.append(
                f"Offload  : hot_vram={self.vram_hot_experts_pct:.1f}%  "
                f"ram_tier2={self.ram_offload_gb:.2f} GB  nvme_tier3={self.nvme_offload_gb:.2f} GB  "
                f"total_weights={self.total_weight_gb:.2f} GB"
            )
        if self.draft_model:
            lines.append(f"Drafter  : {self.draft_model}")
        if self.notes:
            lines.append("Notes    : " + "; ".join(self.notes))
        return "\n".join(lines)


def _compute_max_fitting_ctx(
    model: ModelInfo,
    *,
    kv_mode: str,
    available_kv_gb: float,
    gdn_state_gb: float,
    target_ctx: int,
) -> int:
    kv_bpt = estimate_kv_bytes_per_token(model, kv_mode)
    net_kv_bytes = max(0.0, (available_kv_gb - gdn_state_gb) * _GIB)
    if kv_bpt <= 0.0:
        return min(target_ctx, model.max_position_embeddings)
    raw_tokens = int(net_kv_bytes // kv_bpt)
    if raw_tokens >= target_ctx:
        return min(target_ctx, model.max_position_embeddings)
    if raw_tokens < 512:
        return min(max(256, (raw_tokens // 64) * 64), model.max_position_embeddings)
    # Round down to a clean 512-token boundary.
    snapped = (raw_tokens // 512) * 512
    return min(max(512, snapped), model.max_position_embeddings)


def _resolved_avg_bpw(model: ModelInfo, total_bytes: int) -> float:
    if model.is_prequantized and model.baked_avg_bpw is not None and model.baked_avg_bpw > 0.0:
        return float(model.baked_avg_bpw)
    return (total_bytes * 8.0) / max(1, model.total_params)


def plan_model_fit(
    model_info: ModelInfo | dict[str, Any] | str | Path,
    hw_info: HardwareInfo | None = None,
    *,
    target_ctx: int = 8192,
    prefer_quality: bool = False,
    offline: bool = False,
) -> FitPlan:
    """Select an OOM-safe weight mode, KV mode, context ceiling, and backend."""
    model = resolve_model_info(model_info, offline=offline)
    hw = hw_info if hw_info is not None else detect_hardware()
    req_ctx = max(256, min(int(target_ctx), model.max_position_embeddings))

    notes: list[str] = []
    if int(target_ctx) > model.max_position_embeddings:
        notes.append(f"clamped target_ctx from {target_ctx} to model max {model.max_position_embeddings}")

    activations_gb = _estimate_activations_gb(model, has_cuda=hw.has_cuda)
    gdn_state_gb = estimate_gdn_state_bytes(model, fp8_state=hw.has_cuda) / _GIB

    preq_mode = (
        "prequantized_mate"
        if model.checkpoint_format.startswith("mate")
        else "prequantized_native"
    )
    if model.is_prequantized:
        notes.append(f"pre-quantized checkpoint ({model.checkpoint_format}); weights loaded as-is")

    if not hw.has_cuda:
        return _plan_cpu_fit(
            model,
            hw,
            req_ctx=req_ctx,
            prefer_quality=prefer_quality,
            activations_gb=activations_gb,
            gdn_state_gb=gdn_state_gb,
            notes=notes,
            preq_mode=preq_mode,
        )

    avail_vram = hw.effective_vram_gb
    # Keep a safety buffer for allocator fragmentation and temporary workspace.
    min_margin_gb = round(max(0.75, min(1.50, avail_vram * 0.06)), 3)

    kv_candidates = ("fp16", "r4kv_4b", "r4kv_2b") if prefer_quality else ("r4kv_4b", "r4kv_2b")

    weight_candidates: list[str] = []
    if model.is_prequantized:
        weight_candidates.append(preq_mode)
    else:
        if hw.supports_native_nvfp4 and model.native_format in ("nvfp4", "nvfp4_mxfp8", "mxfp4"):
            weight_candidates.append("native_nvfp4")
        weight_candidates.extend(["cptc_4b", "cptc_3b", "cptc_2b"])

    # Phase 1: Try fully VRAM-resident modes at full target_ctx.
    for w_mode in weight_candidates:
        w_parts = estimate_weight_bytes(model, w_mode)
        w_gb = w_parts["total_bytes"] / _GIB
        for kv_mode in kv_candidates:
            kv_bpt = estimate_kv_bytes_per_token(model, kv_mode)
            kv_gb = (kv_bpt * req_ctx) / _GIB + gdn_state_gb
            used_gb = w_gb + kv_gb + activations_gb
            margin_gb = avail_vram - used_gb
            if margin_gb >= min_margin_gb:
                avg_bpw = _resolved_avg_bpw(model, w_parts["total_bytes"])
                spec_mode, draft_repo = _select_spec_mode(
                    model,
                    backend="fast",
                    weight_mode=w_mode,
                    free_margin_gb=margin_gb,
                )
                return FitPlan(
                    model_name=model.name,
                    arch_family=model.arch_family,
                    weight_mode=w_mode,
                    kv_mode=kv_mode,
                    max_ctx=req_ctx,
                    spec_mode=spec_mode,
                    backend="fast",
                    weights_gb=round(w_gb, 3),
                    kv_cache_gb=round(kv_gb, 3),
                    gdn_state_gb=round(gdn_state_gb, 4),
                    activations_gb=activations_gb,
                    free_margin_gb=round(margin_gb, 3),
                    offload_tier="none",
                    vram_hot_experts_pct=100.0,
                    ram_offload_gb=0.0,
                    nvme_offload_gb=0.0,
                    total_weight_gb=round(w_gb, 3),
                    kv_bytes_per_token=kv_bpt,
                    avg_bpw=avg_bpw,
                    quant_profile=_select_quant_profile(model, w_mode),
                    draft_model=draft_repo,
                    hardware=hw,
                    notes=tuple(notes),
                    is_prequantized=model.is_prequantized,
                    canonical_target=model.canonical_target,
                )

    # Phase 2: Try fully VRAM-resident mode with reduced max_ctx if weights themselves fit.
    for w_mode in weight_candidates:
        w_parts = estimate_weight_bytes(model, w_mode)
        w_gb = w_parts["total_bytes"] / _GIB
        avail_for_kv = avail_vram - w_gb - activations_gb - min_margin_gb
        if avail_for_kv > gdn_state_gb + 0.05:
            kv_mode = "r4kv_2b"
            kv_bpt = estimate_kv_bytes_per_token(model, kv_mode)
            fitted_ctx = _compute_max_fitting_ctx(
                model,
                kv_mode=kv_mode,
                available_kv_gb=avail_for_kv,
                gdn_state_gb=gdn_state_gb,
                target_ctx=req_ctx,
            )
            if fitted_ctx >= 1024:
                kv_gb = (kv_bpt * fitted_ctx) / _GIB + gdn_state_gb
                margin_gb = max(0.0, avail_vram - (w_gb + kv_gb + activations_gb))
                avg_bpw = _resolved_avg_bpw(model, w_parts["total_bytes"])
                notes.append(f"reduced max_ctx to {fitted_ctx} to keep weights resident in VRAM")
                spec_mode, draft_repo = _select_spec_mode(
                    model,
                    backend="fast",
                    weight_mode=w_mode,
                    free_margin_gb=margin_gb,
                )
                return FitPlan(
                    model_name=model.name,
                    arch_family=model.arch_family,
                    weight_mode=w_mode,
                    kv_mode=kv_mode,
                    max_ctx=fitted_ctx,
                    spec_mode=spec_mode,
                    backend="fast",
                    weights_gb=round(w_gb, 3),
                    kv_cache_gb=round(kv_gb, 3),
                    gdn_state_gb=round(gdn_state_gb, 4),
                    activations_gb=activations_gb,
                    free_margin_gb=round(margin_gb, 3),
                    offload_tier="none",
                    vram_hot_experts_pct=100.0,
                    ram_offload_gb=0.0,
                    nvme_offload_gb=0.0,
                    total_weight_gb=round(w_gb, 3),
                    kv_bytes_per_token=kv_bpt,
                    avg_bpw=avg_bpw,
                    quant_profile=_select_quant_profile(model, w_mode),
                    draft_model=draft_repo,
                    hardware=hw,
                    notes=tuple(notes),
                    is_prequantized=model.is_prequantized,
                    canonical_target=model.canonical_target,
                )

    # Phase 3: 3-tier offload (Tier-1 VRAM hot pool + Tier-2 pinned RAM + Tier-3 NVMe).
    w_mode = preq_mode if model.is_prequantized else "cptc_offload_3tier"
    w_parts = estimate_weight_bytes(model, w_mode)
    total_w_gb = w_parts["total_bytes"] / _GIB
    resident_base_gb = w_parts["resident_backbone_bytes"] / _GIB
    routed_gb = w_parts["routed_bytes"] / _GIB
    engram_gb = w_parts["engram_bytes"] / _GIB

    kv_mode = "r4kv_4b"
    kv_bpt = estimate_kv_bytes_per_token(model, kv_mode)
    kv_gb = (kv_bpt * req_ctx) / _GIB + gdn_state_gb

    # Check if r4kv_4b leaves reasonable VRAM for resident weights; step down to r4kv_2b if tight.
    if resident_base_gb + kv_gb + activations_gb + min_margin_gb > avail_vram:
        kv_mode = "r4kv_2b"
        kv_bpt = estimate_kv_bytes_per_token(model, kv_mode)
        kv_gb = (kv_bpt * req_ctx) / _GIB + gdn_state_gb

    vram_weight_budget = max(0.0, avail_vram - kv_gb - activations_gb - min_margin_gb)
    if vram_weight_budget < 0.5:
        fitted_ctx = _compute_max_fitting_ctx(
            model,
            kv_mode=kv_mode,
            available_kv_gb=max(0.25, avail_vram * 0.25),
            gdn_state_gb=gdn_state_gb,
            target_ctx=req_ctx,
        )
        kv_gb = (kv_bpt * fitted_ctx) / _GIB + gdn_state_gb
        vram_weight_budget = max(0.5, avail_vram - kv_gb - activations_gb - min_margin_gb)
        notes.append(f"clamped max_ctx to {fitted_ctx} under tight VRAM offload")
    else:
        fitted_ctx = req_ctx

    if model.is_moe and routed_gb > 0.0:
        vram_for_hot_experts = max(0.0, vram_weight_budget - resident_base_gb)
        hot_experts_gb = min(routed_gb, vram_for_hot_experts)
        vram_weights_gb = min(vram_weight_budget, resident_base_gb + hot_experts_gb)
        hot_pct = (hot_experts_gb / routed_gb) * 100.0
        cold_gb = max(0.0, total_w_gb - vram_weights_gb)
    else:
        # Dense model exceeding VRAM: split layers across GPU and host RAM.
        vram_weights_gb = min(total_w_gb, vram_weight_budget)
        hot_pct = (vram_weights_gb / max(1e-6, total_w_gb)) * 100.0
        cold_gb = max(0.0, total_w_gb - vram_weights_gb)

    ram_budget_gb = max(0.0, hw.ram_avail_gb * 0.80)
    ram_offload_gb = min(cold_gb, ram_budget_gb)
    nvme_offload_gb = max(0.0, cold_gb - ram_offload_gb)
    offload_tier = "ram_nvme" if nvme_offload_gb > 0.05 else "ram_only"

    if engram_gb > 0.0:
        notes.append(f"NGQ2 Engram slab ({engram_gb:.1f} GB) paged via host RAM/NVMe")
    if nvme_offload_gb > hw.nvme_free_gb:
        notes.append(
            f"warning: nvme_offload ({nvme_offload_gb:.1f} GB) exceeds free disk ({hw.nvme_free_gb:.1f} GB)"
        )

    free_margin_gb = max(0.0, avail_vram - (vram_weights_gb + kv_gb + activations_gb))
    avg_bpw = _resolved_avg_bpw(model, w_parts["total_bytes"])
    spec_mode, draft_repo = _select_spec_mode(
        model,
        backend="fast",
        weight_mode="cptc_offload_3tier" if not model.is_prequantized else w_mode,
        free_margin_gb=free_margin_gb,
    )

    return FitPlan(
        model_name=model.name,
        arch_family=model.arch_family,
        weight_mode=w_mode,
        kv_mode=kv_mode,
        max_ctx=fitted_ctx,
        spec_mode=spec_mode,
        backend="fast",
        weights_gb=round(vram_weights_gb, 3),
        kv_cache_gb=round(kv_gb, 3),
        gdn_state_gb=round(gdn_state_gb, 4),
        activations_gb=activations_gb,
        free_margin_gb=round(free_margin_gb, 3),
        offload_tier=offload_tier,
        vram_hot_experts_pct=round(hot_pct, 1),
        ram_offload_gb=round(ram_offload_gb, 3),
        nvme_offload_gb=round(nvme_offload_gb, 3),
        total_weight_gb=round(total_w_gb, 3),
        kv_bytes_per_token=kv_bpt,
        avg_bpw=avg_bpw,
        quant_profile=_select_quant_profile(model, w_mode),
        draft_model=draft_repo,
        hardware=hw,
        notes=tuple(notes),
        is_prequantized=model.is_prequantized,
        canonical_target=model.canonical_target,
    )


def _plan_cpu_fit(
    model: ModelInfo,
    hw: HardwareInfo,
    *,
    req_ctx: int,
    prefer_quality: bool,
    activations_gb: float,
    gdn_state_gb: float,
    notes: list[str],
    preq_mode: str = "prequantized_mate",
) -> FitPlan:
    avail_ram = hw.ram_avail_gb
    min_margin_gb = round(max(1.0, min(4.0, avail_ram * 0.10)), 3)
    kv_candidates = ("fp16", "r4kv_4b", "r4kv_2b") if prefer_quality else ("r4kv_4b", "r4kv_2b")

    if hw.has_avx512:
        notes.append(f"Mojo CPU SIMD path ({hw.cpu_isa}, {hw.cpu_cores} cores)")
    elif hw.has_neon:
        notes.append(f"Mojo ARM NEON path ({hw.cpu_cores} cores)")
    else:
        notes.append(f"Mojo CPU path ({hw.cpu_isa}, {hw.cpu_cores} cores)")

    weight_modes = (preq_mode,) if model.is_prequantized else ("cptc_4b", "cptc_3b", "cptc_2b")
    for w_mode in weight_modes:
        w_parts = estimate_weight_bytes(model, w_mode)
        w_gb = w_parts["total_bytes"] / _GIB
        for kv_mode in kv_candidates:
            kv_bpt = estimate_kv_bytes_per_token(model, kv_mode)
            kv_gb = (kv_bpt * req_ctx) / _GIB + gdn_state_gb
            margin_gb = avail_ram - (w_gb + kv_gb + activations_gb)
            if margin_gb >= min_margin_gb:
                avg_bpw = _resolved_avg_bpw(model, w_parts["total_bytes"])
                spec_mode, draft_repo = _select_spec_mode(
                    model,
                    backend="cpu_mojo",
                    weight_mode=w_mode,
                    free_margin_gb=margin_gb,
                )
                return FitPlan(
                    model_name=model.name,
                    arch_family=model.arch_family,
                    weight_mode=w_mode,
                    kv_mode=kv_mode,
                    max_ctx=req_ctx,
                    spec_mode=spec_mode,
                    backend="cpu_mojo",
                    weights_gb=round(w_gb, 3),
                    kv_cache_gb=round(kv_gb, 3),
                    gdn_state_gb=round(gdn_state_gb, 4),
                    activations_gb=activations_gb,
                    free_margin_gb=round(margin_gb, 3),
                    offload_tier="cpu_ram",
                    vram_hot_experts_pct=0.0,
                    ram_offload_gb=0.0,
                    nvme_offload_gb=0.0,
                    total_weight_gb=round(w_gb, 3),
                    kv_bytes_per_token=kv_bpt,
                    avg_bpw=avg_bpw,
                    quant_profile=_select_quant_profile(model, w_mode),
                    draft_model=draft_repo,
                    hardware=hw,
                    notes=tuple(notes),
                    is_prequantized=model.is_prequantized,
                    canonical_target=model.canonical_target,
                )

    # Host RAM cannot hold full model: spill cold experts/layers to NVMe mmap.
    w_mode = preq_mode if model.is_prequantized else "cptc_offload_3tier"
    w_parts = estimate_weight_bytes(model, w_mode)
    total_w_gb = w_parts["total_bytes"] / _GIB
    kv_mode = "r4kv_4b"
    kv_bpt = estimate_kv_bytes_per_token(model, kv_mode)
    kv_gb = (kv_bpt * req_ctx) / _GIB + gdn_state_gb
    ram_weight_budget = max(1.0, avail_ram - kv_gb - activations_gb - min_margin_gb)
    if ram_weight_budget < 2.0:
        kv_mode = "r4kv_2b"
        kv_bpt = estimate_kv_bytes_per_token(model, kv_mode)
        kv_gb = (kv_bpt * req_ctx) / _GIB + gdn_state_gb
        ram_weight_budget = max(1.0, avail_ram - kv_gb - activations_gb - min_margin_gb)

    in_ram_gb = min(total_w_gb, ram_weight_budget)
    nvme_offload_gb = max(0.0, total_w_gb - in_ram_gb)
    free_margin_gb = max(0.0, avail_ram - (in_ram_gb + kv_gb + activations_gb))
    avg_bpw = _resolved_avg_bpw(model, w_parts["total_bytes"])
    notes.append("streaming cold weights from NVMe experts.mate mmap")

    return FitPlan(
        model_name=model.name,
        arch_family=model.arch_family,
        weight_mode=w_mode,
        kv_mode=kv_mode,
        max_ctx=req_ctx,
        spec_mode="suffix",
        backend="cpu_mojo",
        weights_gb=round(in_ram_gb, 3),
        kv_cache_gb=round(kv_gb, 3),
        gdn_state_gb=round(gdn_state_gb, 4),
        activations_gb=activations_gb,
        free_margin_gb=round(free_margin_gb, 3),
        offload_tier="ram_nvme",
        vram_hot_experts_pct=0.0,
        ram_offload_gb=round(in_ram_gb, 3),
        nvme_offload_gb=round(nvme_offload_gb, 3),
        total_weight_gb=round(total_w_gb, 3),
        kv_bytes_per_token=kv_bpt,
        avg_bpw=avg_bpw,
        quant_profile=_select_quant_profile(model, w_mode),
        draft_model=None,
        hardware=hw,
        notes=tuple(notes),
        is_prequantized=model.is_prequantized,
        canonical_target=model.canonical_target,
    )


__all__ = [
    "FitPlan",
    "HardwareInfo",
    "MODEL_CATALOG",
    "ModelInfo",
    "VALID_BACKENDS",
    "VALID_KV_MODES",
    "VALID_SPEC_MODES",
    "VALID_WEIGHT_MODES",
    "apply_hardware_overrides",
    "detect_hardware",
    "estimate_gdn_state_bytes",
    "estimate_kv_bytes_per_token",
    "estimate_model_from_hf_config",
    "estimate_weight_bytes",
    "plan_model_fit",
    "resolve_model_info",
]
