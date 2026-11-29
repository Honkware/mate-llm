"""End-to-end and unit tests for the C++20 BatchScheduler and epoll HTTP/SSE server."""

from __future__ import annotations

import concurrent.futures
import ctypes
import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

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


@pytest.fixture(scope="module")
def built_binaries(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    out_dir = tmp_path_factory.mktemp("mate_cpp_runtime")
    serve_bin = out_dir / "mate-serve"
    shared_lib = out_dir / "libmate_runtime.so"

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

    cmd_lib = [
        "g++",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-shared",
        "-DMATE_RUNTIME_SHARED_LIB",
        "-pthread",
        str(MATE_SERVE_CPP),
        "-o",
        str(shared_lib),
    ]
    res_lib = subprocess.run(cmd_lib, capture_output=True, text=True, check=False)
    assert res_lib.returncode == 0, f"libmate_runtime.so build failed:\n{res_lib.stderr}"
    assert res_lib.stderr.strip() == "", f"unexpected compiler warnings:\n{res_lib.stderr}"

    return {"serve_bin": serve_bin, "shared_lib": shared_lib, "out_dir": out_dir}


@pytest.fixture(scope="module")
def running_server(built_binaries: dict[str, Path]):
    port = _find_free_port()
    proc = subprocess.Popen(
        [
            str(built_binaries["serve_bin"]),
            "--model",
            "mate-v2-mock",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-batch",
            "16",
            "--max-kv-pages",
            "256",
            "--batch-spec-threshold",
            "0.6",
            "--batch-spec-min",
            "2",
            "--mock-backend",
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

    assert ready, "mate-serve did not become healthy in time"
    yield {"base_url": base_url, "proc": proc, "port": port}

    proc.send_signal(signal.SIGTERM)
    try:
        rc = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)
        pytest.fail("mate-serve did not exit cleanly on SIGTERM")
    assert rc == 0, f"mate-serve exited with non-zero code on SIGTERM: {rc}"


def test_health_and_models(running_server: dict) -> None:
    base = running_server["base_url"]
    status, health, hdrs = _http_json(f"{base}/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["model"] == "mate-v2-mock"
    assert health["max_kv_pages"] == 256
    assert hdrs.get("access-control-allow-origin") == "*"

    status, models, _ = _http_json(f"{base}/v1/models")
    assert status == 200
    assert models["object"] == "list"
    assert len(models["data"]) == 1
    assert models["data"][0]["id"] == "mate-v2-mock"
    assert models["data"][0]["owned_by"] == "mate"


def test_chat_completions_non_streaming_and_sse(running_server: dict) -> None:
    base = running_server["base_url"]
    payload = {
        "model": "mate-v2-mock",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": False,
    }
    status, resp, _ = _http_json(f"{base}/v1/chat/completions", payload)
    assert status == 200
    assert resp["object"] == "chat.completion"
    assert resp["model"] == "mate-v2-mock"
    choice = resp["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] == "Hello from mate-serve C++20 runtime."
    assert choice["finish_reason"] == "stop"
    assert resp["usage"]["completion_tokens"] == 7

    payload_stream = dict(payload, stream=True)
    status, events, hdrs = _http_sse(f"{base}/v1/chat/completions", payload_stream)
    assert status == 200
    assert "text/event-stream" in hdrs.get("content-type", "")
    assert events[-1][1] == "[DONE]"

    pieces: list[str] = []
    saw_role = False
    saw_finish = False
    for _, raw_data in events[:-1]:
        chunk = json.loads(raw_data)
        assert chunk["object"] == "chat.completion.chunk"
        delta = chunk["choices"][0]["delta"]
        if delta.get("role") == "assistant":
            saw_role = True
        if "content" in delta:
            pieces.append(delta["content"])
        if chunk["choices"][0]["finish_reason"] == "stop":
            saw_finish = True

    assert saw_role
    assert saw_finish
    assert "".join(pieces) == "Hello from mate-serve C++20 runtime."


def test_completions_non_streaming_and_sse(running_server: dict) -> None:
    base = running_server["base_url"]
    payload = {
        "model": "mate-v2-mock",
        "prompt": "Complete this prompt",
        "max_tokens": 4,
        "stream": False,
    }
    status, resp, _ = _http_json(f"{base}/v1/completions", payload)
    assert status == 200
    assert resp["object"] == "text_completion"
    assert resp["choices"][0]["text"] == "Hello from mate-serve"
    assert resp["choices"][0]["finish_reason"] == "length"
    assert resp["usage"]["completion_tokens"] == 4

    status, events, _ = _http_sse(f"{base}/v1/completions", dict(payload, stream=True))
    assert status == 200
    assert events[-1][1] == "[DONE]"
    text = "".join(json.loads(d)["choices"][0]["text"] for _, d in events[:-1])
    assert text == "Hello from mate-serve"
    assert json.loads(events[-2][1])["choices"][0]["finish_reason"] == "length"


def test_anthropic_messages_non_streaming_and_sse(running_server: dict) -> None:
    base = running_server["base_url"]
    payload = {
        "model": "mate-v2-mock",
        "system": "Be concise.",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Ping"}]}
        ],
        "max_tokens": 16,
        "stream": False,
    }
    status, resp, _ = _http_json(f"{base}/v1/messages", payload)
    assert status == 200
    assert resp["type"] == "message"
    assert resp["role"] == "assistant"
    assert resp["stop_reason"] == "end_turn"
    assert resp["content"][0]["type"] == "text"
    assert resp["content"][0]["text"] == "Hello from mate-serve C++20 runtime."
    assert resp["usage"]["output_tokens"] == 7

    status, events, hdrs = _http_sse(f"{base}/v1/messages", dict(payload, stream=True))
    assert status == 200
    assert "text/event-stream" in hdrs.get("content-type", "")

    event_names = [ev for ev, _ in events]
    assert event_names[0] == "message_start"
    assert event_names[1] == "content_block_start"
    assert event_names[-3] == "content_block_stop"
    assert event_names[-2] == "message_delta"
    assert event_names[-1] == "message_stop"

    deltas = [
        json.loads(data)["delta"]["text"]
        for ev, data in events
        if ev == "content_block_delta"
    ]
    assert "".join(deltas) == "Hello from mate-serve C++20 runtime."
    msg_delta = json.loads(events[-2][1])
    assert msg_delta["delta"]["stop_reason"] == "end_turn"
    assert msg_delta["usage"]["output_tokens"] == 7


def test_http_error_codes(running_server: dict) -> None:
    base = running_server["base_url"]
    status, _, _ = _http_json(f"{base}/does-not-exist")
    assert status == 404

    status, _, hdrs = _http_json(f"{base}/v1/chat/completions", method="GET")
    assert status == 405
    assert "POST" in hdrs.get("allow", "")

    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=b"{not valid json",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 400


def test_concurrent_eight_clients_continuous_batching(running_server: dict) -> None:
    base = running_server["base_url"]

    def _call(idx: int) -> str:
        if idx % 2 == 0:
            status, events, _ = _http_sse(
                f"{base}/v1/chat/completions",
                {
                    "model": "mate-v2-mock",
                    "messages": [{"role": "user", "content": f"client {idx}"}],
                    "max_tokens": 16,
                    "stream": True,
                },
            )
            assert status == 200
            assert events[-1][1] == "[DONE]"
            return "".join(
                json.loads(d)["choices"][0]["delta"].get("content", "")
                for _, d in events[:-1]
            )
        status, resp, _ = _http_json(
            f"{base}/v1/messages",
            {
                "model": "mate-v2-mock",
                "messages": [{"role": "user", "content": f"client {idx}"}],
                "max_tokens": 16,
                "stream": False,
            },
        )
        assert status == 200
        return resp["content"][0]["text"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_call, range(8)))

    assert all(r == "Hello from mate-serve C++20 runtime." for r in results)

    # Confirm all KV pages were released back to the pool once requests finished.
    status, health, _ = _http_json(f"{base}/health")
    assert status == 200
    assert health["active_requests"] == 0
    assert health["queued_requests"] == 0
    assert health["free_kv_pages"] == health["max_kv_pages"]


def test_scheduler_kv_pages_and_adaptive_draft_len(built_binaries: dict[str, Path]) -> None:
    # Verify C ABI adaptive_draft_len via libmate_runtime.so.
    lib = ctypes.CDLL(str(built_binaries["shared_lib"]))
    lib.mate_runtime_adaptive_draft_len.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
    ]
    lib.mate_runtime_adaptive_draft_len.restype = ctypes.c_int32

    def _call_adl(probs: list[float], max_k: int, thresh: float, min_k: int) -> int:
        arr = (ctypes.c_float * len(probs))(*probs)
        return int(lib.mate_runtime_adaptive_draft_len(arr, len(probs), max_k, thresh, min_k))

    # Threshold <= 0 disables gating.
    assert _call_adl([0.05, 0.02, 0.01, 0.01], 4, 0.0, 1) == 4
    # High confidence drafts full max_k.
    assert _call_adl([0.92, 0.88, 0.75, 0.65, 0.61], 5, 0.6, 2) == 5
    # Low confidence stops at batch_spec_min.
    assert _call_adl([0.1, 0.1, 0.1, 0.1, 0.1], 5, 0.6, 2) == 2
    # Mid-sequence drop stops right after the low-confidence step.
    assert _call_adl([0.9, 0.85, 0.4, 0.95, 0.95], 5, 0.6, 2) == 3

    # Compile and run a direct C++20 unit test for BatchScheduler KV page reservation/release.
    harness_cpp = built_binaries["out_dir"] / "test_scheduler_unit.cpp"
    harness_bin = built_binaries["out_dir"] / "test_scheduler_unit"
    harness_cpp.write_text(
        r"""
#include "scheduler.hpp"
#include <cassert>
#include <iostream>

using namespace mate::runtime;

int main() {
    // 1. adaptive_draft_len edge cases.
    assert(adaptive_draft_len({}, 5, 0.5f, 1) == 0);
    assert(adaptive_draft_len({0.1f, 0.1f, 0.1f}, 3, 0.0f, 1) == 3);
    assert(adaptive_draft_len({0.1f, 0.1f, 0.1f}, 3, 0.5f, 2) == 2);
    assert(adaptive_draft_len({0.9f, 0.8f, 0.2f, 0.9f}, 4, 0.5f, 2) == 3);

    // 2. KV page reservation, backpressure, release on finish, and release on cancel.
    SchedulerConfig cfg;
    cfg.max_batch_size = 4;
    cfg.max_kv_pages = 3;
    cfg.page_size = 4;
    cfg.max_spec_k = 5;
    cfg.batch_spec_threshold = 0.7f;
    cfg.batch_spec_min = 2;

    BatchScheduler sched(cfg);
    DeterministicMockBackend backend("unit-mock");
    assert(sched.free_kv_pages() == 3);

    // Request 1 needs 2 pages initially (5 prompt + 1 = 6 tokens -> 2 pages of size 4).
    RequestState r1;
    r1.prompt_tokens = {1, 10, 11, 12, 13};
    r1.max_tokens = 2;
    uint64_t id1 = sched.enqueue(r1);

    // Request 2 also needs 2 pages, so it must stay queued until r1 releases its pages.
    RequestState r2;
    r2.prompt_tokens = {1, 20, 21, 22, 23};
    r2.max_tokens = 3;
    uint64_t id2 = sched.enqueue(r2);

    // Step 1: only r1 is admitted (2 pages used, 1 free).
    assert(sched.step_once(backend) == 1);
    assert(sched.used_kv_pages() == 2);
    assert(sched.free_kv_pages() == 1);
    assert(sched.queued_count() == 1);
    // Mock backend returns draft_probs {0.92, 0.85, 0.78, 0.65, 0.55}; threshold 0.7 -> k=4.
    assert(sched.current_draft_k() == 4);

    // Step 2: r1 hits max_tokens=2, finishes, and releases its 2 KV pages immediately.
    assert(sched.step_once(backend) == 1);
    assert(sched.used_kv_pages() == 0);
    assert(sched.free_kv_pages() == 3);
    RequestState out1;
    assert(sched.get_request(id1, out1));
    assert(out1.status == RequestStatus::Finished);
    assert(out1.finish_reason == "length");
    assert(out1.kv_pages.empty());

    // Step 3: now r2 is admitted and reserves 2 pages.
    assert(sched.step_once(backend) == 1);
    assert(sched.used_kv_pages() == 2);
    assert(sched.queued_count() == 0);

    // Cancel r2 mid-generation and verify immediate KV page release.
    assert(sched.cancel(id2));
    assert(sched.used_kv_pages() == 0);
    assert(sched.free_kv_pages() == 3);
    assert(sched.active_count() == 0);

    std::cout << "OK\n";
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
    assert res_compile.returncode == 0, f"unit harness compile failed:\n{res_compile.stderr}"
    res_run = subprocess.run([str(harness_bin)], capture_output=True, text=True, check=False)
    assert res_run.returncode == 0, f"unit harness failed:\n{res_run.stderr}"
    assert res_run.stdout.strip() == "OK"
