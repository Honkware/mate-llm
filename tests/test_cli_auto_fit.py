"""Comprehensive tests for mate.auto_fit and CLI fit/run subcommands."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mate.auto_fit import (
    FitPlan,
    HardwareInfo,
    VALID_BACKENDS,
    VALID_KV_MODES,
    VALID_SPEC_MODES,
    VALID_WEIGHT_MODES,
    apply_hardware_overrides,
    detect_hardware,
    estimate_gdn_state_bytes,
    estimate_kv_bytes_per_token,
    estimate_model_from_hf_config,
    estimate_weight_bytes,
    plan_model_fit,
    resolve_model_info,
)
from mate.cli import build_parser, main


# Canonical hardware profiles for deterministic testing.
HW_8GB = HardwareInfo(
    has_cuda=True,
    gpu_name="RTX 4060 8GB",
    gpu_count=1,
    vram_total_gb=8.0,
    vram_free_gb=8.0,
    compute_capability="sm_89",
    ram_total_gb=16.0,
    ram_avail_gb=14.0,
    cpu_cores=8,
    cpu_isa="avx2",
)

HW_16GB = HardwareInfo(
    has_cuda=True,
    gpu_name="RTX 4080 16GB",
    gpu_count=1,
    vram_total_gb=16.0,
    vram_free_gb=16.0,
    compute_capability="sm_89",
    ram_total_gb=32.0,
    ram_avail_gb=28.0,
    cpu_cores=12,
    cpu_isa="avx2",
)

HW_24GB_L4 = HardwareInfo(
    has_cuda=True,
    gpu_name="NVIDIA L4",
    gpu_count=1,
    vram_total_gb=24.0,
    vram_free_gb=24.0,
    compute_capability="sm_89",
    ram_total_gb=64.0,
    ram_avail_gb=54.0,
    cpu_cores=12,
    cpu_isa="avx512_vnni",
)

HW_32GB_5090 = HardwareInfo(
    has_cuda=True,
    gpu_name="NVIDIA GeForce RTX 5090",
    gpu_count=1,
    vram_total_gb=32.0,
    vram_free_gb=32.0,
    compute_capability="sm_120a",
    ram_total_gb=64.0,
    ram_avail_gb=56.0,
    cpu_cores=16,
    cpu_isa="avx512_vnni",
)

HW_96GB_PRO6000 = HardwareInfo(
    has_cuda=True,
    gpu_name="NVIDIA RTX PRO 6000 Blackwell",
    gpu_count=1,
    vram_total_gb=96.0,
    vram_free_gb=96.0,
    compute_capability="sm_120a",
    ram_total_gb=192.0,
    ram_avail_gb=170.0,
    cpu_cores=32,
    cpu_isa="avx512_vnni",
)

HW_CPU_AVX512 = HardwareInfo(
    has_cuda=False,
    gpu_name="CPU",
    ram_total_gb=64.0,
    ram_avail_gb=54.0,
    cpu_cores=16,
    cpu_isa="avx512_vnni",
)

HW_CPU_NEON_16GB = HardwareInfo(
    has_cuda=False,
    gpu_name="CPU",
    ram_total_gb=16.0,
    ram_avail_gb=13.5,
    cpu_cores=10,
    cpu_isa="neon",
)


def _assert_valid_plan(plan: FitPlan, hw: HardwareInfo) -> None:
    assert plan.weight_mode in VALID_WEIGHT_MODES
    assert plan.kv_mode in VALID_KV_MODES
    assert plan.spec_mode in VALID_SPEC_MODES
    assert plan.backend in VALID_BACKENDS
    assert plan.max_ctx >= 256
    assert plan.weights_gb > 0.0
    assert plan.kv_cache_gb > 0.0
    assert plan.activations_gb > 0.0
    assert plan.free_margin_gb >= 0.0
    if hw.has_cuda:
        assert plan.backend == "fast"
        used = plan.weights_gb + plan.kv_cache_gb + plan.activations_gb
        assert used <= hw.effective_vram_gb + 0.05
    else:
        assert plan.backend == "cpu_mojo"
        used = plan.weights_gb + plan.kv_cache_gb + plan.activations_gb
        assert used <= hw.ram_avail_gb + 0.05

    table = plan.format_table()
    assert table.isascii()
    assert len(table.splitlines()) <= 16
    for col in ("weights", "kv_cache", "activations", "free_margin", "offload_tier"):
        assert col in table


@pytest.mark.parametrize(
    "hw",
    [HW_8GB, HW_16GB, HW_24GB_L4, HW_32GB_5090, HW_96GB_PRO6000, HW_CPU_AVX512, HW_CPU_NEON_16GB],
)
@pytest.mark.parametrize(
    "model_id",
    ["Qwen/Qwen3-8B", "Qwen/Qwen3.8-27B", "Inkling-2-Mini", "Qwen/Qwen3.8-Flash-Next", "Hy4-Flash"],
)
def test_full_hardware_and_model_matrix_oom_safe(hw: HardwareInfo, model_id: str) -> None:
    plan = plan_model_fit(model_id, hw, target_ctx=8192)
    _assert_valid_plan(plan, hw)


def test_dense_qwen3_8b_across_hardware_tiers() -> None:
    p8 = plan_model_fit("Qwen/Qwen3-8B", HW_8GB, target_ctx=8192)
    assert p8.backend == "fast"
    assert p8.weight_mode == "cptc_4b"
    assert p8.kv_mode == "r4kv_4b"
    assert p8.offload_tier == "none"
    assert p8.max_ctx == 8192
    assert p8.spec_mode == "dflash"

    # Quality-first on 24GB L4 upgrades KV cache to FP16 while keeping 4b CPTC weights.
    p24_q = plan_model_fit("qwen3:8b", HW_24GB_L4, target_ctx=8192, prefer_quality=True)
    assert p24_q.weight_mode == "cptc_4b"
    assert p24_q.kv_mode == "fp16"
    assert p24_q.offload_tier == "none"

    p_cpu = plan_model_fit("Qwen3-8B", HW_CPU_NEON_16GB, target_ctx=8192)
    assert p_cpu.backend == "cpu_mojo"
    assert p_cpu.weight_mode == "cptc_4b"
    assert p_cpu.offload_tier == "cpu_ram"
    assert p_cpu.spec_mode == "suffix"
    assert p_cpu.hardware.has_neon is True


def test_hybrid_gdn_qwen38_27b_bitwidth_and_state() -> None:
    model = resolve_model_info("Qwen/Qwen3.8-27B")
    assert model.arch_family == "hybrid_gdn"
    assert model.num_gdn_layers == 48
    assert model.num_attn_layers == 16

    # GDN recurrent state must be non-zero and smaller in H2-FP8 than FP32.
    gdn_fp8 = estimate_gdn_state_bytes(model, fp8_state=True)
    gdn_fp32 = estimate_gdn_state_bytes(model, fp8_state=False)
    assert gdn_fp8 > 0
    assert gdn_fp8 < gdn_fp32 * 0.4

    # 8 GB cannot fit 27B resident -> falls back cleanly to 3-tier offload.
    p8 = plan_model_fit(model, HW_8GB, target_ctx=8192)
    assert p8.weight_mode == "cptc_offload_3tier"
    assert p8.offload_tier == "ram_only"

    # 16 GB steps down to 3b CPTC resident.
    p16 = plan_model_fit(model, HW_16GB, target_ctx=8192)
    assert p16.weight_mode == "cptc_3b"
    assert p16.offload_tier == "none"

    # 24 GB L4 and 32 GB 5090 fit 4b CPTC resident with native MTP drafter.
    p24 = plan_model_fit(model, HW_24GB_L4, target_ctx=8192)
    assert p24.weight_mode == "cptc_4b"
    assert p24.offload_tier == "none"
    assert p24.spec_mode == "native_mtp"
    assert p24.gdn_state_gb > 0.0

    p32_q = plan_model_fit(model, HW_32GB_5090, target_ctx=8192, prefer_quality=True)
    assert p32_q.weight_mode == "cptc_4b"
    assert p32_q.kv_mode == "fp16"


def test_inkling_looped_moe_blackwell_vs_ada_and_cpu() -> None:
    model = resolve_model_info("thinkingmachines/Inkling-2-Mini")
    assert model.arch_family == "inkling_loop_moe"
    assert model.num_loops == 2
    assert model.logical_attn_layers == 48

    # 16 GB Ada -> 3b CPTC resident with Inkling MTP.
    p16 = plan_model_fit(model, HW_16GB, target_ctx=8192)
    assert p16.weight_mode == "cptc_3b"
    assert p16.spec_mode == "inkling_mtp"
    assert p16.offload_tier == "none"

    # 24 GB L4 (sm_89) is not Blackwell -> picks cptc_4b, never native_nvfp4.
    p24 = plan_model_fit(model, HW_24GB_L4, target_ctx=8192)
    assert p24.weight_mode == "cptc_4b"
    assert p24.spec_mode == "inkling_mtp"
    assert p24.offload_tier == "none"

    # 32 GB RTX 5090 (sm_120a) and 96 GB PRO 6000 (sm_120a) unlock native_nvfp4!
    p32 = plan_model_fit(model, HW_32GB_5090, target_ctx=8192)
    assert p32.weight_mode == "native_nvfp4"
    assert p32.quant_profile == "inkling_pro6000_native"
    assert p32.spec_mode == "inkling_mtp"
    assert p32.offload_tier == "none"

    p96 = plan_model_fit(model, HW_96GB_PRO6000, target_ctx=32768, prefer_quality=True)
    assert p96.weight_mode == "native_nvfp4"
    assert p96.kv_mode == "fp16"
    assert p96.max_ctx == 32768

    # 8 GB GPU offloads cold experts cleanly to RAM.
    p8 = plan_model_fit(model, HW_8GB, target_ctx=8192)
    assert p8.weight_mode == "cptc_offload_3tier"
    assert p8.offload_tier in ("ram_only", "ram_nvme")
    assert 0.0 < p8.vram_hot_experts_pct < 100.0

    # CPU-only host runs Mojo backend with suffix speculation.
    p_cpu = plan_model_fit(model, HW_CPU_AVX512, target_ctx=8192)
    assert p_cpu.backend == "cpu_mojo"
    assert p_cpu.spec_mode == "suffix"
    assert p_cpu.weight_mode == "cptc_4b"


def test_large_130b_plus_moe_offload_and_pro6000_resident() -> None:
    # Qwen3.8-Flash-Next (176B total) offloads on 8/16/24/32 GB, resident on 96 GB PRO 6000.
    p8 = plan_model_fit("Qwen3.8-Flash-Next", HW_8GB, target_ctx=8192)
    assert p8.weight_mode == "cptc_offload_3tier"
    assert p8.offload_tier == "ram_nvme"
    assert p8.nvme_offload_gb > 0.0

    p24 = plan_model_fit("Qwen3.8-Flash-Next", HW_24GB_L4, target_ctx=8192)
    assert p24.weight_mode == "cptc_offload_3tier"
    assert p24.offload_tier == "ram_only"
    assert p24.vram_hot_experts_pct > p8.vram_hot_experts_pct

    p32 = plan_model_fit("Qwen3.8-Flash-Next", HW_32GB_5090, target_ctx=8192)
    assert p32.weight_mode == "cptc_offload_3tier"
    assert p32.vram_hot_experts_pct > p24.vram_hot_experts_pct

    p96 = plan_model_fit("Qwen3.8-Flash-Next", HW_96GB_PRO6000, target_ctx=8192)
    assert p96.weight_mode == "cptc_4b"
    assert p96.offload_tier == "none"
    assert p96.vram_hot_experts_pct == 100.0

    # Hy4-Flash (219B total) needs 3b resident on 96 GB PRO 6000 and 3-tier offload on <=32 GB.
    hy_32 = plan_model_fit("Hy4-Flash", HW_32GB_5090, target_ctx=8192)
    assert hy_32.weight_mode == "cptc_offload_3tier"
    assert hy_32.offload_tier in ("ram_only", "ram_nvme")

    hy_96 = plan_model_fit("Hy4-Flash", HW_96GB_PRO6000, target_ctx=8192)
    assert hy_96.weight_mode == "cptc_3b"
    assert hy_96.quant_profile == "hy4_flash_3b_resident"
    assert hy_96.offload_tier == "none"

    # CPU-only with tight RAM streams cold weights from NVMe.
    hy_cpu_16 = plan_model_fit("Hy4-Flash", HW_CPU_NEON_16GB, target_ctx=8192)
    assert hy_cpu_16.backend == "cpu_mojo"
    assert hy_cpu_16.weight_mode == "cptc_offload_3tier"
    assert hy_cpu_16.offload_tier == "ram_nvme"
    assert hy_cpu_16.nvme_offload_gb > 0.0


def test_kv_compression_ratios_and_context_clamping() -> None:
    model = resolve_model_info("Qwen3-8B")
    b_fp16 = estimate_kv_bytes_per_token(model, "fp16")
    b_r4 = estimate_kv_bytes_per_token(model, "r4kv_4b")
    b_r2 = estimate_kv_bytes_per_token(model, "r4kv_2b")
    assert b_fp16 == pytest.approx(147456.0)
    assert b_fp16 / b_r4 == pytest.approx(16.0 / 4.5, rel=1e-4)
    assert b_fp16 / b_r2 == pytest.approx(16.0 / 2.5, rel=1e-4)

    # Asking for 262K ctx on Qwen3-8B clamps to model max (40960) and fits on 8GB using r4kv_2b or cptc_3b.
    p_long = plan_model_fit(model, HW_8GB, target_ctx=262144)
    assert p_long.max_ctx <= model.max_position_embeddings
    assert p_long.offload_tier == "none"
    _assert_valid_plan(p_long, HW_8GB)


def test_estimate_model_from_hf_config_offline_all_arch_types() -> None:
    dense_cfg = {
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
    m_dense = estimate_model_from_hf_config(dense_cfg, name="custom-qwen3-8b")
    assert m_dense.arch_family == "dense"
    assert 7.8 <= m_dense.total_params_b <= 8.5
    assert m_dense.active_params == m_dense.total_params

    # Hybrid GDN wrapped inside text_config (multimodal VLM config.json layout).
    gdn_cfg = {
        "model_type": "qwen3_8_vl",
        "text_config": {
            "model_type": "qwen3_8_text",
            "num_hidden_layers": 64,
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_attention_heads": 40,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "layer_types": ["linear_attention" if (i % 4 != 3) else "full_attention" for i in range(64)],
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
        },
    }
    m_gdn = estimate_model_from_hf_config(gdn_cfg, name="custom-gdn-27b")
    assert m_gdn.arch_family == "hybrid_gdn"
    assert m_gdn.num_gdn_layers == 48
    assert m_gdn.num_attn_layers == 16
    assert 24.0 <= m_gdn.total_params_b <= 29.0

    # Looped MoE with native NVFP4/MXFP8 quantization_config.
    loop_moe_cfg = {
        "model_type": "inkling2_loop",
        "num_hidden_layers": 24,
        "num_loops": 2,
        "hidden_size": 2304,
        "num_attention_heads": 18,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1152,
        "vocab_size": 201024,
        "max_position_embeddings": 262144,
        "quantization_config": {"quant_method": "nvfp4", "high_precision_layers": "mxfp8"},
    }
    m_loop = estimate_model_from_hf_config(loop_moe_cfg, name="custom-inkling")
    assert m_loop.arch_family == "inkling_loop_moe"
    assert m_loop.num_loops == 2
    assert m_loop.logical_attn_layers == 48
    assert m_loop.native_format == "nvfp4_mxfp8"
    assert m_loop.is_moe is True
    assert m_loop.active_params < m_loop.total_params * 0.25

    p_loop_5090 = plan_model_fit(loop_moe_cfg, HW_32GB_5090, target_ctx=8192)
    assert p_loop_5090.weight_mode == "native_nvfp4"
    assert p_loop_5090.spec_mode == "inkling_mtp"

    # Large MoE with Engram table.
    big_moe_cfg = {
        "model_type": "qwen3_next_moe",
        "num_hidden_layers": 48,
        "full_attention_interval": 4,
        "hidden_size": 2560,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 640,
        "n_shared_experts": 1,
        "vocab_size": 248320,
        "engram_vocab_size": 100_000_000,
        "engram_dim": 512,
    }
    m_big = estimate_model_from_hf_config(big_moe_cfg, name="custom-175b-moe")
    assert m_big.arch_family == "moe_hybrid"
    assert m_big.engram_params == 51_200_000_000
    assert m_big.total_params_b > 170.0
    w_parts = estimate_weight_bytes(m_big, "cptc_offload_3tier")
    assert w_parts["engram_bytes"] > 10_000_000_000


def test_hardware_detection_and_overrides() -> None:
    hw = detect_hardware()
    assert hw.cpu_cores >= 1
    assert hw.ram_total_gb > 0.0

    # Explicit VRAM override promotes CPU host to GPU, and 0 demotes to CPU-only.
    sim_gpu = apply_hardware_overrides(HW_CPU_AVX512, vram_gb=24.0, ram_gb=64.0)
    assert sim_gpu.has_cuda is True
    assert sim_gpu.effective_vram_gb == 24.0
    assert sim_gpu.compute_capability == "sm_89"

    sim_bw = apply_hardware_overrides(HW_CPU_AVX512, vram_gb=32.0, compute_capability="sm_120a")
    assert sim_bw.supports_native_nvfp4 is True
    assert sim_bw.cc_major == 12

    sim_cpu = apply_hardware_overrides(HW_32GB_5090, vram_gb=0.0, ram_gb=32.0)
    assert sim_cpu.has_cuda is False
    assert sim_cpu.effective_vram_gb == 0.0
    assert sim_cpu.ram_total_gb == 32.0


def test_cli_fit_json_and_table_with_local_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model_dir = tmp_path / "offline_qwen3_8b"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 36,
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "max_position_embeddings": 40960,
            }
        ),
        encoding="utf-8",
    )

    main(["fit", str(model_dir), "--ctx", "8192", "--vram-gb", "24", "--ram-gb", "64", "--json"])
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["model_name"] == "offline_qwen3_8b"
    assert data["backend"] == "fast"
    assert data["weight_mode"] == "cptc_4b"
    assert data["kv_mode"] == "r4kv_4b"
    assert data["max_ctx"] == 8192
    assert set(data["budget"].keys()) == {"weights", "kv_cache", "activations", "free_margin", "offload_tier"}
    assert data["budget"]["offload_tier"] == "none"

    # Human-readable table output mode.
    main(["fit", "Qwen/Qwen3.8-Flash-Next", "--vram-gb", "24", "--ram-gb", "64"])
    table_out = capsys.readouterr().out
    assert "MATE Auto-Fit Plan: Qwen3.8-Flash-Next" in table_out
    assert "cptc_offload_3tier" in table_out
    for col in ("weights", "kv_cache", "activations", "free_margin", "offload_tier"):
        assert col in table_out

    # CPU-only override via --vram-gb 0.
    main(["fit", "Inkling-2-Mini", "--vram-gb", "0", "--ram-gb", "32", "--json"])
    cpu_data = json.loads(capsys.readouterr().out)
    assert cpu_data["backend"] == "cpu_mojo"
    assert cpu_data["spec_mode"] == "suffix"


def test_cli_run_dry_run_modes_exit_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    # Interactive mode dry-run (human-readable + JSON block).
    main(["run", "Qwen/Qwen3.8-27B", "--vram-gb", "24", "--ram-gb", "64", "--ctx", "8192", "--dry-run"])
    out = capsys.readouterr().out
    assert "MATE Auto-Fit Plan: Qwen3.8-27B" in out
    assert "Resolved launch config:" in out
    assert '"mode": "interactive"' in out
    assert '"weight_mode": "cptc_4b"' in out

    # One-shot prompt dry-run with --json.
    main(
        [
            "run",
            "Qwen/Qwen3-8B",
            "--prompt",
            "Explain R4KV compression.",
            "--max-tokens",
            "128",
            "--vram-gb",
            "8",
            "--ram-gb",
            "16",
            "--dry-run",
            "--json",
        ]
    )
    one_shot = json.loads(capsys.readouterr().out)
    assert one_shot["mode"] == "one_shot"
    assert one_shot["prompt"] == "Explain R4KV compression."
    assert one_shot["max_tokens"] == 128
    assert one_shot["launch_flags"]["weight_mode"] == "cptc_4b"
    assert one_shot["launch_flags"]["max_seq_len"] == 8192

    # Headless --serve dry-run on Blackwell 5090 with Inkling-2-Mini.
    main(
        [
            "run",
            "Inkling-2-Mini",
            "--serve",
            "--port",
            "8123",
            "--ctx",
            "16384",
            "--vram-gb",
            "32",
            "--compute-cap",
            "sm_120a",
            "--dry-run",
            "--json",
        ]
    )
    srv = json.loads(capsys.readouterr().out)
    assert srv["mode"] == "serve"
    assert srv["port"] == 8123
    assert srv["launch_flags"]["weight_mode"] == "native_nvfp4"
    assert srv["launch_flags"]["spec_mode"] == "inkling_mtp"
    assert srv["launch_flags"]["backend"] == "hybrid"
    assert srv["launch_flags"]["max_seq_len"] == 16384


def test_cli_run_wires_serve_and_one_shot_execution(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import mate.server as server_mod

    captured_serve: dict[str, object] = {}

    def _fake_serve_model(**kwargs):
        captured_serve.update(kwargs)

    monkeypatch.setattr(server_mod, "serve_model", _fake_serve_model)
    main(["run", "Qwen/Qwen3-8B", "--serve", "--port", "9001", "--vram-gb", "16", "--ctx", "4096"])
    _ = capsys.readouterr()
    assert captured_serve["model_id_or_path"] == "Qwen/Qwen3-8B"
    assert captured_serve["port"] == 9001
    assert captured_serve["max_seq_len"] == 4096
    assert captured_serve["quantize_bits"] == 4
    assert captured_serve["kv_backend"] == "r4kv"
    assert captured_serve["backend"] == "fast"

    # One-shot prompt path streams chunks to stdout.
    class _FakeEngine:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def stream_chat(self, messages, max_tokens=256, temperature=0.7):
            assert messages[-1]["content"] == "Say hi"
            assert max_tokens == 32
            yield SimpleNamespace(text="hello ")
            yield SimpleNamespace(text="mate")

    monkeypatch.setattr(server_mod, "_load_model_and_tokenizer", lambda *a, **kw: ("fake_model", "fake_tok"))
    monkeypatch.setattr(server_mod, "MateEngine", _FakeEngine)

    main(["run", "Qwen/Qwen3-8B", "--prompt", "Say hi", "--max-tokens", "32", "--vram-gb", "0", "--ram-gb", "32"])
    out = capsys.readouterr().out
    assert "hello mate" in out


def test_existing_cli_subcommands_remain_intact() -> None:
    parser = build_parser()
    assert parser.parse_args(["bench"]).cmd == "bench"
    assert parser.parse_args(["inspect", "ckpt.safetensors"]).cmd == "inspect"
    assert parser.parse_args(["quantize", "src_dir", "-o", "out.safetensors"]).cmd == "quantize"
    srv = parser.parse_args(["serve", "Qwen/Qwen3-4B", "--port", "8080"])
    assert srv.cmd == "serve" and srv.port == 8080 and srv.backend == "auto"
    chat = parser.parse_args(["chat", "Qwen/Qwen3-4B", "--max-tokens", "128"])
    assert chat.cmd == "chat" and chat.max_tokens == 128 and chat.backend == "auto"


def test_auto_fit_and_cli_hygiene() -> None:
    root = Path(__file__).resolve().parent.parent
    step_marker = "#" + " Step "
    forbidden_term = "pre" + "set"
    for rel in ("mate/auto_fit.py", "mate/cli.py", "tests/test_cli_auto_fit.py"):
        text = (root / rel).read_text(encoding="utf-8")
        assert text.isascii(), f"non-ASCII character found in {rel}"
        assert "\u2014" not in text
        assert step_marker not in text
        assert forbidden_term not in text.lower(), f"forbidden term found in {rel}"
