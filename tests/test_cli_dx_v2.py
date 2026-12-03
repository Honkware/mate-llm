"""Tests for CLI DX v2: mate.toml config, mate launch, mate ps, mate rm, and server flags."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mate import cli
from mate.cli import (
    _apply_config_to_parser,
    _call_serve_model,
    _load_mate_config,
    build_parser,
    main,
)


def test_mate_toml_precedence_and_cli_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "home"
    user_cfg = fake_home / ".config" / "mate" / "config.toml"
    user_cfg.parent.mkdir(parents=True)
    user_cfg.write_text(
        'host = "0.0.0.0"\n'
        "port = 9001\n"
        "[serve]\n"
        "ctx = 16384\n"
        'api_key = "from-user"\n'
        "idle_unload = 300\n",
        encoding="utf-8",
    )

    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "mate.toml").write_text(
        "[serve]\n"
        "port = 9002\n"
        'api_key = "from-cwd"\n',
        encoding="utf-8",
    )

    explicit_cfg = tmp_path / "override.toml"
    explicit_cfg.write_text(
        "[serve]\n"
        "port = 9003\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.chdir(workdir)

    merged = _load_mate_config(explicit_cfg)
    assert merged["host"] == "0.0.0.0"
    assert merged["serve"]["ctx"] == 16384
    assert merged["serve"]["api_key"] == "from-cwd"
    assert merged["serve"]["port"] == 9003
    assert merged["serve"]["idle_unload"] == 300

    # Apply to parser: config defaults take effect, explicit CLI flags win.
    p = build_parser()
    _apply_config_to_parser(p, merged)
    args_from_cfg = p.parse_args(["serve", "Qwen/Qwen3-8B"])
    assert args_from_cfg.host == "0.0.0.0"
    assert args_from_cfg.port == 9003
    assert args_from_cfg.max_seq_len == 16384
    assert args_from_cfg.api_key == "from-cwd"
    assert args_from_cfg.idle_unload == 300

    p2 = build_parser()
    _apply_config_to_parser(p2, merged)
    args_cli_win = p2.parse_args(
        ["serve", "Qwen/Qwen3-8B", "--port", "7777", "--api-key", "cli-key", "--keep-alive", "60"]
    )
    assert args_cli_win.port == 7777
    assert args_cli_win.api_key == "cli-key"
    assert args_cli_win.idle_unload == 60
    assert args_cli_win.max_seq_len == 16384


def test_mate_toml_invalid_and_missing_fail_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_home = tmp_path / "empty_home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.chdir(tmp_path)

    bad_toml = tmp_path / "mate.toml"
    bad_toml.write_text("this is [not valid toml ==", encoding="utf-8")

    cfg = _load_mate_config(tmp_path / "does_not_exist.toml")
    assert cfg == {}
    err = capsys.readouterr().err
    assert "warning:" in err


def test_launch_claude_dry_run_and_extra_args(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "_http_get_json", lambda url, timeout=2.0: (None, None))

    main(
        [
            "launch",
            "claude",
            "--model",
            "qwen3.8:27b",
            "--port",
            "8123",
            "--dry-run",
            "--",
            "--print",
            "hello",
        ]
    )
    out = capsys.readouterr().out
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:8123" in out
    assert "ANTHROPIC_API_KEY=mate-local" in out
    assert "ANTHROPIC_MODEL=qwen3.8:27b" in out
    assert "# background server:" in out
    assert "command: claude --print hello" in out


def test_launch_opencode_and_codex_dry_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "_http_get_json", lambda url, timeout=2.0: (None, None))

    main(["launch", "opencode", "--dry-run"])
    out = capsys.readouterr().out
    assert "OPENAI_BASE_URL=http://127.0.0.1:8000/v1" in out
    assert "OPENAI_API_KEY=mate-local" in out
    assert "OPENAI_MODEL=" in out
    assert "command: opencode" in out

    main(["launch", "codex", "-m", "my-model", "--api-key", "tok-123", "--dry-run"])
    out2 = capsys.readouterr().out
    assert "OPENAI_BASE_URL=http://127.0.0.1:8000/v1" in out2
    assert "OPENAI_API_KEY=tok-123" in out2
    assert "OPENAI_MODEL=my-model" in out2
    assert "command: codex" in out2


def test_launch_uses_running_server_and_executes_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli,
        "_http_get_json",
        lambda url, timeout=2.0: (200, {"status": "ok", "model": "Honkware/Qwen3.8-27B-MATE-3b"}),
    )
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/usr/bin/{name}")

    captured: dict[str, Any] = {}

    def fake_call(cmd: list[str], env: dict[str, str] | None = None) -> int:
        captured["cmd"] = cmd
        captured["env"] = env or {}
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)

    main(["launch", "claude", "--", "-p", "hi"])
    assert captured["cmd"] == ["claude", "-p", "hi"]
    assert captured["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8000"
    assert captured["env"]["ANTHROPIC_MODEL"] == "Honkware/Qwen3.8-27B-MATE-3b"


def test_launch_missing_binary_prints_install_hint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli,
        "_http_get_json",
        lambda url, timeout=2.0: (200, {"status": "ok", "model": "demo-model"}),
    )
    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)

    with pytest.raises(SystemExit) as excinfo:
        main(["launch", "claude"])
    assert excinfo.value.code == 127
    err = capsys.readouterr().err
    assert "not found on PATH" in err
    assert "claude-code" in err


def test_ps_online_and_offline(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_get_online(url: str, timeout: float = 2.0) -> tuple[int | None, dict[str, Any] | None]:
        if url.endswith("/v1/stats"):
            return 200, {
                "active_requests": 3,
                "memory_watchdog": {
                    "current_used_bytes": 12 * (1024**3),
                    "total_vram_bytes": 24 * (1024**3),
                },
                "uptime_s": 3725,
            }
        if url.endswith("/props"):
            return 200, {
                "model": "Honkware/Qwen3.8-27B-MATE-3b",
                "max_seq_len": 32768,
                "kv_backend": "r4kv",
            }
        return 404, None

    monkeypatch.setattr(cli, "_http_get_json", fake_get_online)
    main(["ps", "--port", "8080"])
    out = capsys.readouterr().out
    assert "MODEL" in out
    assert "Honkware/Qwen3.8-27B-MATE-3b" in out
    assert "32768" in out
    assert "12.0/24.0 GB (r4kv)" in out
    assert "1h 2m" in out

    main(["ps", "--port", "8080", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "Honkware/Qwen3.8-27B-MATE-3b"
    assert payload["active_requests"] == 3

    monkeypatch.setattr(cli, "_http_get_json", lambda url, timeout=2.0: (None, None))
    main(["ps", "--port", "8080"])
    out_off = capsys.readouterr().out
    assert "No MATE server running on http://127.0.0.1:8080" in out_off


def test_rm_deletes_cached_model_with_yes_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    hub_cache = tmp_path / "hf_hub"
    repo_dir = hub_cache / "models--Honkware--Qwen3.8-27B-MATE-3b"
    snap_dir = repo_dir / "snapshots" / "abc123"
    snap_dir.mkdir(parents=True)
    (snap_dir / "weights.bin").write_bytes(b"x" * 4096)

    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))

    main(["rm", "Honkware/Qwen3.8-27B-MATE-3b", "-y"])
    out = capsys.readouterr().out
    assert "Removed Honkware/Qwen3.8-27B-MATE-3b" in out
    assert "4.00 KB reclaimed" in out
    assert not repo_dir.exists()

    # Removing again when missing should exit 1 cleanly.
    with pytest.raises(SystemExit) as excinfo:
        main(["rm", "Honkware/Qwen3.8-27B-MATE-3b", "-y"])
    assert excinfo.value.code == 1


def test_rm_respects_alias_and_abort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    hub_cache = tmp_path / "hf_hub"
    repo_dir = hub_cache / "models--Qwen--Qwen3-8B"
    (repo_dir / "snapshots" / "rev1").mkdir(parents=True)
    (repo_dir / "snapshots" / "rev1" / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")

    main(["rm", "qwen3-8b"])
    assert "Aborted." in capsys.readouterr().out
    assert repo_dir.exists()

    main(["rm", "qwen3-8b", "--yes"])
    assert not repo_dir.exists()


def test_server_flags_and_signature_safe_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = build_parser()
    srv_args = p.parse_args(["serve", "Qwen/Qwen3-8B", "--api-key", "k1", "--idle-unload", "120"])
    assert srv_args.api_key == "k1"
    assert srv_args.idle_unload == 120

    run_args = p.parse_args(["run", "Qwen/Qwen3-8B", "--serve", "--keep-alive", "45"])
    assert run_args.idle_unload == 45

    monkeypatch.setenv("MATE_API_KEY", "env-secret")
    assert cli._resolve_api_key(run_args) == "env-secret"
    assert cli._resolve_api_key(srv_args) == "k1"

    # Legacy serve_model signature without api_key / idle_unload must not raise TypeError.
    received_legacy: dict[str, Any] = {}

    def legacy_serve(model_id_or_path: str, host: str = "127.0.0.1", port: int = 8000) -> None:
        received_legacy.update(model=model_id_or_path, host=host, port=port)

    _call_serve_model(
        legacy_serve,
        model_id_or_path="demo",
        host="127.0.0.1",
        port=8000,
        api_key="secret",
        idle_unload=60,
    )
    assert received_legacy == {"model": "demo", "host": "127.0.0.1", "port": 8000}

    # New serve_model signature receives api_key and idle_unload.
    received_new: dict[str, Any] = {}

    def new_serve(
        model_id_or_path: str,
        api_key: str | None = None,
        idle_unload: int = 0,
    ) -> None:
        received_new.update(model=model_id_or_path, api_key=api_key, idle_unload=idle_unload)

    _call_serve_model(
        new_serve,
        model_id_or_path="demo",
        api_key="secret",
        idle_unload=60,
    )
    assert received_new == {"model": "demo", "api_key": "secret", "idle_unload": 60}

    # Live serve_model uses idle_unload_seconds; _call_serve_model must translate idle_unload.
    received_seconds: dict[str, Any] = {}

    def live_style_serve(
        model_id_or_path: str,
        api_key: str | None = None,
        idle_unload_seconds: float = 0.0,
    ) -> None:
        received_seconds.update(
            model=model_id_or_path,
            api_key=api_key,
            idle_unload_seconds=idle_unload_seconds,
        )

    _call_serve_model(
        live_style_serve,
        model_id_or_path="demo",
        api_key="secret",
        idle_unload=90,
    )
    assert received_seconds == {
        "model": "demo",
        "api_key": "secret",
        "idle_unload_seconds": 90,
    }


def test_cli_version_entrypoint_and_lazy_torch_import(capsys: pytest.CaptureFixture[str]) -> None:
    import os
    import sys
    from mate._version import __version__

    p = build_parser()
    with pytest.raises(SystemExit) as excinfo:
        p.parse_args(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out

    # Importing mate.cli must stay lightweight (no eager torch import).
    repo_root = str(Path(__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": repo_root}
    res = subprocess.run(
        [sys.executable, "-c", "import sys, mate.cli; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    # `python -m mate --version` must execute cleanly via mate/__main__.py.
    ver_res = subprocess.run(
        [sys.executable, "-m", "mate", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert ver_res.returncode == 0, ver_res.stderr
    assert __version__ in ver_res.stdout


def test_launch_dry_run_forwards_server_auth_and_thinking_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "_http_get_json", lambda url, timeout=2.0: (None, None))
    main(
        [
            "launch",
            "claude",
            "-m",
            "demo",
            "--api-key",
            "tok-1",
            "--offline",
            "--no-thinking",
            "--reasoning-effort",
            "low",
            "--dry-run",
        ]
    )
    out = capsys.readouterr().out
    bg_line = next(line for line in out.splitlines() if line.startswith("# background server:"))
    assert "--api-key tok-1" in bg_line
    assert "--offline" in bg_line
    assert "--no-thinking" in bg_line
    assert "--reasoning-effort low" in bg_line


def test_bench_exits_cleanly_when_source_benchmark_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_pkg_file = tmp_path / "site-packages" / "mate" / "cli.py"
    fake_pkg_file.parent.mkdir(parents=True)
    fake_pkg_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(cli, "__file__", str(fake_pkg_file))

    with pytest.raises(SystemExit) as excinfo:
        main(["bench"])
    assert excinfo.value.code == 1
    assert "mojo/bench.mojo" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["launch", "--help"],
        ["ps", "--help"],
        ["rm", "--help"],
    ],
)
def test_cli_help_commands(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    p = build_parser()
    with pytest.raises(SystemExit) as excinfo:
        p.parse_args(argv)
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out
