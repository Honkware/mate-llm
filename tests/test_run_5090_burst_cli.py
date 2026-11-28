"""CLI, dry-run, synthetic rival, and burst runner tests for Track C RTX 5090."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import run_5090_rival_burst as burst
from benchmarks.frontier_showdown_protocol import (
    PROTOCOL_VERSION,
    ShowdownCell,
    load_lane_checkpoint,
    record_cell_checkpoint,
)


TRACK_C_RUNNER = Path("/home/antigravity/.colab_sessions/run_5090_track_c.py")


def _load_track_c_module() -> Any:
    if not TRACK_C_RUNNER.is_file():
        pytest.skip("Track C host runner script not present on this machine")
    spec = importlib.util.spec_from_file_location("run_5090_track_c", TRACK_C_RUNNER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_burst_cli_help_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "run_5090_rival_burst.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in ("--stage", "--out-json", "--manifest", "--resume", "--dry-run", "--skip-evict", "--seed", "--prompt-dir"):
        assert flag in proc.stdout


def test_burst_arg_parser_flags_and_required_out_json() -> None:
    parser = burst.build_arg_parser()
    parsed = parser.parse_args(
        [
            "--stage",
            "2",
            "--out-json",
            "/tmp/out.json",
            "--manifest",
            "/tmp/manifest.json",
            "--resume",
            "--dry-run",
            "--skip-evict",
            "--seed",
            "42",
            "--prompt-dir",
            "/tmp/prompts",
        ]
    )
    assert parsed.stage == "2"
    assert parsed.out_json == "/tmp/out.json"
    assert parsed.manifest == "/tmp/manifest.json"
    assert parsed.resume is True
    assert parsed.dry_run is True
    assert parsed.skip_evict is True
    assert parsed.seed == 42
    assert parsed.prompt_dir == "/tmp/prompts"

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--stage", "all", "--dry-run"])
    assert exc.value.code == 2


def test_burst_dry_run_all_stages_and_oom_rowcap_rules(tmp_path: Path) -> None:
    out_json = tmp_path / "lane_5090_dry.json"
    prompt_dir = tmp_path / "prompts"

    rc = burst.main(
        [
            "--stage",
            "all",
            "--out-json",
            str(out_json),
            "--dry-run",
            "--prompt-dir",
            str(prompt_dir),
            "--seed",
            "20261126",
        ]
    )
    assert rc == 0
    assert out_json.is_file()

    ckpt = load_lane_checkpoint(out_json)
    assert ckpt["protocol_version"] == PROTOCOL_VERSION
    assert ckpt["lane_id"] == "mate_lane_5090_burst"
    assert ckpt["hw_tier"] == "runpod_5090"
    assert ckpt["dry_run"] is True
    assert len(ckpt["stage_summaries"]) == 3

    stage_models = [s["model"] for s in ckpt["stage_summaries"]]
    assert stage_models == ["Inkling-2-Mini", "Qwen3.8-27B", "Qwen3.8-Flash-Next"]
    for summary in ckpt["stage_summaries"]:
        assert summary["hf_cache_eviction"]["action"] == "dry_run_planned"

    # Stage 1 ingine-batch contiguous BF16 KV OOM rule at B>=64, ctx>=2048.
    batched = ckpt["batched_cells"]
    ingine_oom = [
        b
        for b in batched
        if b["engine"] == "ingine-batch" and b["batch_size"] >= 64 and b["context_len"] >= 2048
    ]
    assert len(ingine_oom) >= 1
    for b in ingine_oom:
        assert b["status"] == "oom"
        assert b["max_ctx_at_b64"] == 640

    # Stage 2 Basalt hard row cap B=16 and OOM at B=64, ctx=8192.
    basalt_b64_8k = [
        b
        for b in batched
        if b["engine"] == "Basalt" and b["batch_size"] >= 64 and b["context_len"] >= 8192
    ]
    assert len(basalt_b64_8k) >= 1
    for b in basalt_b64_8k:
        assert b["status"] == "oom"
        assert b["telemetry"]["hard_row_cap"] == 16

    basalt_rowcap = [
        b
        for b in batched
        if b["engine"] == "Basalt" and b["batch_size"] > 16 and b["context_len"] < 8192
    ]
    assert len(basalt_rowcap) >= 1
    for b in basalt_rowcap:
        assert b["status"] == "row_cap_exceeded"

    # Ensure llama.cpp baseline cells were injected for all three stages.
    llama_models = {c["model"] for c in ckpt["cells"] if c["engine"] == "llama.cpp"}
    assert llama_models == {"Inkling-2-Mini", "Qwen3.8-27B", "Qwen3.8-Flash-Next"}


def test_burst_dry_run_single_stage_skip_evict_and_resume(tmp_path: Path) -> None:
    out_json = tmp_path / "lane_5090_stage3.json"
    prompt_dir = tmp_path / "prompts"

    # Pre-seed one MEASURED Stage 3 cell to verify --resume skips it cleanly.
    seed_cell = ShowdownCell(
        cell_id="r5090_s3_3_flashnext_llama_cpp",
        section="3",
        model="Qwen3.8-Flash-Next",
        engine="llama.cpp",
        variant="IQ3_S-hybrid",
        hw_tier="runpod_5090",
        evidence_tag="MEASURED",
        status="ok",
        context_depth=128,
        batch_size=1,
        decode_tok_s=12.5,
    )
    record_cell_checkpoint(out_json, "mate_lane_5090_burst", "runpod_5090", seed_cell)

    rc = burst.main(
        [
            "--stage",
            "3",
            "--out-json",
            str(out_json),
            "--resume",
            "--dry-run",
            "--skip-evict",
            "--prompt-dir",
            str(prompt_dir),
        ]
    )
    assert rc == 0

    ckpt = load_lane_checkpoint(out_json)
    assert len(ckpt["stage_summaries"]) == 1
    s3 = ckpt["stage_summaries"][0]
    assert s3["stage"] == 3
    assert s3["model"] == "Qwen3.8-Flash-Next"
    assert s3["hf_cache_eviction"]["action"] == "skipped"
    assert s3["counts"]["resumed_skipped"] >= 1

    preserved = next(c for c in ckpt["cells"] if c["cell_id"] == seed_cell.cell_id)
    assert preserved["evidence_tag"] == "MEASURED"
    assert preserved["decode_tok_s"] == 12.5


def test_synthetic_rival_invocation_ok_oom_and_lossy_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_file = tmp_path / "prompts.json"
    prompt_file.write_text(json.dumps({"prompts": ["hello"]}), encoding="ascii")
    pinfo = {"prompt_file": str(prompt_file), "max_new_tokens": 16}

    def _make_script(name: str, body: str) -> Path:
        script = tmp_path / name
        script.write_text(f"#!/usr/bin/env python3\n{body}\n", encoding="ascii")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        return script

    ok_bin = _make_script(
        "fake_ingine_ok.py",
        'import json; print("warmup done"); print(json.dumps({"decode_tok_s": 148.2, "peak_vram_gb": 21.4}))',
    )
    monkeypatch.setenv("MATE_RIVAL_INGINE_BIN", str(ok_bin))
    det_ok = burst.detect_rival("ingine")
    assert det_ok["installed"] is True
    assert det_ok["path"] == str(ok_bin)

    res_ok = burst._invoke_rival_cell(
        "ingine",
        det_ok,
        pinfo,
        section="1A",
        model="Inkling-2-Mini",
        batch_size=1,
        context_len=128,
        temperature=0.0,
    )
    assert res_ok["ran"] is True
    assert res_ok["status"] == "ok"
    assert res_ok["parsed"]["decode_tok_s"] == pytest.approx(148.2)
    assert res_ok["parsed"]["peak_vram_gb"] == pytest.approx(21.4)

    oom_bin = _make_script(
        "fake_ingine_oom.py",
        'import sys; print("CUDA error: out of memory", file=sys.stderr); sys.exit(1)',
    )
    res_oom = burst._invoke_rival_cell(
        "ingine",
        {"installed": True, "path": str(oom_bin)},
        pinfo,
        section="2",
        model="Inkling-2-Mini",
        batch_size=64,
        context_len=2048,
        temperature=0.0,
    )
    assert res_oom["status"] == "oom"

    lossy_bin = _make_script(
        "fake_fngine_lossy.py",
        'import json; print("enabled stand-in expert fallback"); print(json.dumps({"decode_tok_s": 90.0, "psr_max_abs_diff": 0.12}))',
    )
    res_lossy = burst._invoke_rival_cell(
        "fngine",
        {"installed": True, "path": str(lossy_bin)},
        pinfo,
        section="3",
        model="Qwen3.8-Flash-Next",
        batch_size=1,
        context_len=128,
        temperature=0.0,
    )
    assert res_lossy["status"] == "quarantined_lossy"


def test_track_c_runner_payload_secret_redaction_and_guaranteed_termination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load_track_c_module()

    # Verify API key redaction in repr and error sanitization.
    fake_secret = "rpa_SUPERSECRETKEYVALUE_NEVER_PRINT_1234567890"
    client_probe = runner.RunPodClient(fake_secret)
    assert fake_secret not in repr(client_probe)
    sanitized = runner._sanitize_error_body(f"auth failed for {fake_secret}", fake_secret)
    assert fake_secret not in sanitized
    assert "[REDACTED]" in sanitized

    # Verify disk floor guard and payload structure.
    with pytest.raises(ValueError):
        runner.build_provision_payload(
            pod_name="mate-5090-track-c-test",
            container_disk_gb=50,
            volume_disk_gb=100,
        )

    payload = runner.build_provision_payload(
        pod_name="mate-5090-track-c-test",
        container_disk_gb=100,
        volume_disk_gb=220,
    )
    assert payload["gpu"]["id"] == "NVIDIA GeForce RTX 5090"
    assert payload["gpu"]["count"] == 1
    assert payload["startSsh"] is True
    assert "22/tcp" in payload["ports"]
    assert payload["mounts"]["persistent"]["size"] >= 200

    # Build synthetic staging files so run_live_burst exercises real pre-flight checks.
    tarball = tmp_path / "mate_sync_waveabc.tar.gz"
    libmate = tmp_path / "libmate.so"
    rt_dir = tmp_path / "mojo_rt"
    rt_dir.mkdir()
    for lib_name in runner.MOJO_RT_LIBS:
        (rt_dir / lib_name).write_bytes(b"rt")
    prebuilt = tmp_path / "mate_cuda_ext_native.so"
    manifest = tmp_path / "mate_lane_5090_burst.json"
    ssh_key = tmp_path / "id_ed25519"
    ssh_pub = tmp_path / "id_ed25519.pub"
    tarball.write_bytes(b"tar")
    libmate.write_bytes(b"so")
    prebuilt.write_bytes(b"cuda")
    manifest.write_text(json.dumps({"lane_id": "mate_lane_5090_burst", "cells": [], "batched_cells": []}), encoding="ascii")
    ssh_key.write_text("dummy-private", encoding="ascii")
    ssh_pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey mate-test\n", encoding="ascii")

    # Skip ELF binary inspection on dummy byte files in this unit test.
    monkeypatch.setattr(runner, "_which", lambda _name: None)

    class FakeRunPodClient:
        def __init__(self) -> None:
            self.pods: dict[str, dict[str, Any]] = {}
            self.deleted_ids: list[str] = []

        def get_gpu_catalog(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return [
                {
                    "id": "NVIDIA GeForce RTX 5090",
                    "name": "RTX 5090",
                    "memory": 32,
                    "availability": "LOW",
                    "community": True,
                    "secure": True,
                    "price": {"community": 0.69, "secure": 1.39},
                    "cudaVersions": [{"version": "13.2", "available": True}],
                    "dataCenters": [{"id": "EU-RO-1", "availability": "LOW"}],
                }
            ]

        def get_ssh_keys(self) -> list[str]:
            return ["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey mate-test"]

        def update_ssh_keys(self, keys: list[str]) -> list[str]:
            return keys

        def create_pod(self, req_payload: dict[str, Any]) -> dict[str, Any]:
            pod = {
                "id": "pod-fake-5090",
                "name": req_payload["name"],
                "status": "RUNNING",
                "ssh": {"direct": {"host": "198.51.100.10", "port": 22222, "username": "root"}},
            }
            self.pods[pod["id"]] = pod
            return pod

        def get_pod(self, pod_id: str) -> dict[str, Any]:
            return self.pods[pod_id]

        def list_pods(self) -> list[dict[str, Any]]:
            return list(self.pods.values())

        def delete_pod(self, pod_id: str) -> None:
            self.deleted_ids.append(pod_id)
            self.pods.pop(pod_id, None)

        def terminate_pod_action(self, pod_id: str) -> None:
            self.delete_pod(pod_id)

    fake_client = FakeRunPodClient()

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ssh" and "runpod-ssh-ready" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, stdout="runpod-ssh-ready\n", stderr="")
        if cmd[0] == "scp":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "ssh":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", _fake_subprocess_run)

    args = runner.build_arg_parser().parse_args(
        [
            "--live",
            "--max-minutes",
            "1",
            "--tarball",
            str(tarball),
            "--libmate",
            str(libmate),
            "--mojo-rt-dir",
            str(rt_dir),
            "--prebuilt-cuda-so",
            str(prebuilt),
            "--manifest",
            str(manifest),
            "--results-dir",
            str(tmp_path / "results"),
            "--ssh-key",
            str(ssh_key),
        ]
    )

    with pytest.raises(runner.DeadlineExceededError):
        runner.run_live_burst(args, client=fake_client)

    assert fake_client.deleted_ids == ["pod-fake-5090"]
    assert fake_client.list_pods() == []


def test_track_c_cleanup_all_only_terminates_matching_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load_track_c_module()

    cfg = tmp_path / "config.toml"
    cfg.write_text('[default]\napi_key = "rpa_dummy_test_key_for_unit_test"\n', encoding="ascii")

    active_pods = [
        {"id": "pod-track-c-1", "name": "mate-5090-track-c-20261128-010000", "status": "RUNNING"},
        {"id": "pod-unrelated-9", "name": "other-user-pod", "status": "RUNNING"},
    ]
    deleted: list[str] = []

    class FakeCleanupClient:
        def __init__(self, _api_key: str) -> None:
            pass

        def list_pods(self) -> list[dict[str, Any]]:
            return [p for p in active_pods if p["id"] not in deleted]

        def delete_pod(self, pod_id: str) -> None:
            deleted.append(pod_id)

    monkeypatch.setattr(runner, "RunPodClient", FakeCleanupClient)
    rc = runner.main(["--cleanup-all", "--config", str(cfg), "--json"])
    assert rc == 0
    assert deleted == ["pod-track-c-1"]


def test_track_c_dry_run_install_rivals_and_frontier_quality_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = _load_track_c_module()

    cfg = tmp_path / "config.toml"
    dummy_secret = "rpa_DRYRUN_UNIT_TEST_SECRET_NEVER_LEAK_999"
    cfg.write_text(f'[default]\napi_key = "{dummy_secret}"\n', encoding="ascii")

    tarball = tmp_path / "mate_sync_waveabc.tar.gz"
    libmate = tmp_path / "libmate.so"
    rt_dir = tmp_path / "mojo_rt"
    rt_dir.mkdir()
    for lib_name in runner.MOJO_RT_LIBS:
        (rt_dir / lib_name).write_bytes(b"rt")
    prebuilt = tmp_path / "mate_cuda_ext_native.so"
    manifest = tmp_path / "mate_lane_5090_burst.json"
    ssh_key = tmp_path / "id_ed25519"
    results_dir = tmp_path / "f2_results"
    tarball.write_bytes(b"tar")
    libmate.write_bytes(b"so")
    prebuilt.write_bytes(b"cuda")
    manifest.write_text(
        json.dumps({"lane_id": "mate_lane_5090_burst", "cells": [], "batched_cells": []}),
        encoding="ascii",
    )
    ssh_key.write_text("dummy-private", encoding="ascii")

    monkeypatch.setattr(runner, "_which", lambda _name: None)

    base_argv = [
        "--dry-run",
        "--json",
        "--config",
        str(cfg),
        "--tarball",
        str(tarball),
        "--libmate",
        str(libmate),
        "--mojo-rt-dir",
        str(rt_dir),
        "--prebuilt-cuda-so",
        str(prebuilt),
        "--manifest",
        str(manifest),
        "--results-dir",
        str(results_dir),
        "--ssh-key",
        str(ssh_key),
    ]

    # Default flags enable both --install-rivals and --run-frontier-quality.
    rc = runner.main(base_argv)
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert dummy_secret not in raw_out
    plan = json.loads(raw_out)
    assert plan["pod_created"] is False
    assert plan["install_rivals"] is True
    assert plan["run_frontier_quality"] is True

    remote_cmd = plan["remote_command"]
    for token in (
        "timeout 300",
        "pip install -q vllm",
        "exllamav3",
        "exllamav2",
        "llama.cpp",
        "-DGGML_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=120",
        "llama-bench",
        "llama-cli",
        "WARN: rival install skipped",
        "benchmarks/bench_frontier_quality.py",
        "--target inkling --out-json /workspace/frontier_quality_inkling_5090.json",
        "--target qwen38_27b --out-json /workspace/frontier_quality_qwen38_5090.json",
    ):
        assert token in remote_cmd, f"missing expected token {token!r} in remote_command"

    # Validate generated bash script parses cleanly without executing it.
    syntax_check = subprocess.run(
        ["bash", "-n", "-c", remote_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax_check.returncode == 0, f"bash -n failed: {syntax_check.stderr}"

    downloads_joined = "\n".join(plan["download_commands"])
    assert "/workspace/frontier_quality_inkling_5090.json" in downloads_joined
    assert "/workspace/frontier_quality_qwen38_5090.json" in downloads_joined
    assert str(results_dir / "frontier_quality_inkling_5090.json") in downloads_joined
    assert str(results_dir / "frontier_quality_qwen38_5090.json") in downloads_joined

    # Opt-out flags cleanly disable rival installation and frontier quality steps.
    rc_off = runner.main([*base_argv, "--no-install-rivals", "--no-run-frontier-quality"])
    assert rc_off == 0
    raw_off = capsys.readouterr().out
    assert dummy_secret not in raw_off
    plan_off = json.loads(raw_off)
    assert plan_off["install_rivals"] is False
    assert plan_off["run_frontier_quality"] is False
    assert "pip install -q vllm" not in plan_off["remote_command"]
    assert "exllamav3" not in plan_off["remote_command"]
    assert "-DGGML_CUDA=ON" not in plan_off["remote_command"]
    assert "bench_frontier_quality.py" not in plan_off["remote_command"]
    downloads_off = "\n".join(plan_off["download_commands"])
    assert "frontier_quality_inkling_5090.json" not in downloads_off
    assert "frontier_quality_qwen38_5090.json" not in downloads_off

    syntax_check_off = subprocess.run(
        ["bash", "-n", "-c", plan_off["remote_command"]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax_check_off.returncode == 0, f"bash -n failed: {syntax_check_off.stderr}"
