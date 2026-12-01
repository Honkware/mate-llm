"""Unit tests for Wave 3D core/frontier CUDA extension split and S2b DH wrappers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mate import cuda_ext
from mate.cuda_ext import _build


def test_core_frontier_source_lists_and_syntax() -> None:
    assert len(_build._CORE_SOURCE_FILES) == 7
    assert len(_build._FRONTIER_SOURCE_FILES) == 9
    assert "mate_spec_gpu.cu" in _build._CORE_SOURCE_FILES
    assert "mate_frontier_module.cu" in _build._FRONTIER_SOURCE_FILES
    assert "mate_frontier_module.cu" in _build._CUDA_SOURCE_FILES
    assert set(_build._CORE_SOURCE_FILES).isdisjoint(set(_build._FRONTIER_SOURCE_FILES))

    report = _build.verify_cuda_source_syntax()
    assert report["ascii_only"] is True
    assert report["balanced_delimiters"] is True
    assert "frontier_module" in report
    assert report["frontier_module"]["ascii_only"] is True
    assert report["frontier_module"]["balanced_delimiters"] is True


def test_proxy_core_and_unknown_do_not_trigger_frontier() -> None:
    calls = {"frontier": 0}
    core_mod = SimpleNamespace(
        mate_cuda_signed_fwht=lambda *a, **kw: "signed_fwht",
        mate_cuda_spec_verify_and_advance=lambda *a, **kw: "core_spec_verify",
        mate_cuda_inkling_dyn_conv4=lambda *a, **kw: "core_inkling_conv4",
    )
    frontier_mod = SimpleNamespace(
        mate_cuda_moe_route_topk=lambda *a, **kw: "moe_route",
        mate_cuda_e8_decode_attn_v3=lambda *a, **kw: "e8_v3",
        MateAsyncOffloadManager=object,
    )

    def load_frontier():
        calls["frontier"] += 1
        return frontier_mod

    proxy = _build._CoreFrontierExtProxy(core_mod, load_frontier)
    assert proxy.frontier_loaded is False

    # Core ops resolve directly without triggering frontier build.
    assert proxy.mate_cuda_signed_fwht() == "signed_fwht"
    assert proxy.mate_cuda_spec_verify_and_advance() == "core_spec_verify"
    assert proxy.mate_cuda_inkling_dyn_conv4() == "core_inkling_conv4"
    assert calls["frontier"] == 0
    assert proxy.frontier_loaded is False

    # Probing nonexistent ops must NOT trigger frontier compilation.
    assert hasattr(proxy, "nonexistent_op") is False
    assert hasattr(proxy, "mate_cuda_totally_fake_kernel") is False
    with pytest.raises(AttributeError):
        getattr(proxy, "nonexistent_op")
    assert calls["frontier"] == 0
    assert proxy.frontier_loaded is False

    # dir() lists both core and known frontier ops without triggering frontier build.
    names = dir(proxy)
    assert "mate_cuda_signed_fwht" in names
    assert "mate_cuda_moe_route_topk" in names
    assert "MateAsyncOffloadManager" in names
    assert calls["frontier"] == 0
    assert proxy.frontier_loaded is False

    # Accessing an actual frontier op lazily loads frontier exactly once.
    assert hasattr(proxy, "mate_cuda_moe_route_topk") is True
    assert calls["frontier"] == 1
    assert proxy.frontier_loaded is True
    assert proxy.mate_cuda_moe_route_topk() == "moe_route"
    assert proxy.mate_cuda_e8_decode_attn_v3() == "e8_v3"
    assert proxy.MateAsyncOffloadManager is object
    assert calls["frontier"] == 1

    # Missing attribute after frontier is loaded still raises AttributeError.
    assert hasattr(proxy, "still_missing") is False


def test_core_and_frontier_fingerprints_are_independent(tmp_path, monkeypatch) -> None:
    csrc = tmp_path / "csrc"
    csrc.mkdir()
    for fname in _build._CUDA_TRACKED_FILES:
        (csrc / fname).write_text(f"// {fname}\n", encoding="ascii")

    monkeypatch.setattr(_build, "_CSRC_PATH", csrc / "mate_cuda_kernels.cu")
    monkeypatch.setattr(_build, "_FRONTIER_CSRC_PATH", csrc / "mate_frontier_module.cu")
    monkeypatch.setenv("MATE_CUDA_EXT_CACHE", str(tmp_path / "cache"))

    core_fp_1 = _build._core_build_fingerprint()
    frontier_fp_1 = _build._frontier_build_fingerprint()
    assert core_fp_1["flags_hash"] != frontier_fp_1["flags_hash"]

    core_dir = _build._core_cache_build_dir(core_fp_1)
    frontier_dir = _build._frontier_cache_build_dir(frontier_fp_1)
    assert core_dir != frontier_dir
    assert "mate_cuda_core_" in core_dir.name
    assert "mate_cuda_frontier_" in frontier_dir.name

    # Touching a frontier file must NOT invalidate the core fingerprint.
    (csrc / "mate_moe_gemv.cu").write_text("// modified frontier\n", encoding="ascii")
    core_fp_2 = _build._core_build_fingerprint()
    frontier_fp_2 = _build._frontier_build_fingerprint()
    assert core_fp_2["src_hash"] == core_fp_1["src_hash"]
    assert frontier_fp_2["src_hash"] != frontier_fp_1["src_hash"]

    # Touching a core file must NOT invalidate the frontier fingerprint.
    (csrc / "mate_gemv_v3.cu").write_text("// modified core\n", encoding="ascii")
    core_fp_3 = _build._core_build_fingerprint()
    frontier_fp_3 = _build._frontier_build_fingerprint()
    assert core_fp_3["src_hash"] != core_fp_2["src_hash"]
    assert frontier_fp_3["src_hash"] == frontier_fp_2["src_hash"]


def test_s2b_python_wrappers_forward_optional_dh_args(monkeypatch) -> None:
    recorded: list[tuple[str, tuple]] = []

    class _FakeExt:
        def mate_cuda_residual_rmsnorm_fwht_i8(self, *args):
            recorded.append(("res", args))
            return ("i8", "sc", "res")

        def mate_cuda_swiglu_packed_fwht_i8(self, *args):
            recorded.append(("swiglu", args))
            return ("i8", "sc")

    monkeypatch.setattr(cuda_ext, "get_cuda_ext", lambda: _FakeExt())

    x = torch.zeros((1, 128), dtype=torch.float32)
    res = torch.zeros((1, 128), dtype=torch.float32)
    w = torch.ones((128,), dtype=torch.float32)
    signs = torch.ones((128,), dtype=torch.int8)
    dh_signs = torch.ones((128,), dtype=torch.int8)

    # Without DH args: 9 positional args for backward compatibility.
    cuda_ext.residual_rmsnorm_fwht_i8(x, res, w, signs, subspace_dim=128)
    assert recorded[-1][0] == "res"
    assert len(recorded[-1][1]) == 9

    # With DH args: 11 positional args including dh_out_signs and dh_subspace_dim.
    cuda_ext.residual_rmsnorm_fwht_i8(
        x, res, w, signs, subspace_dim=128, dh_out_signs=dh_signs, dh_subspace_dim=64
    )
    assert recorded[-1][0] == "res"
    assert len(recorded[-1][1]) == 11
    assert recorded[-1][1][9] is dh_signs
    assert recorded[-1][1][10] == 64

    gate_up = torch.zeros((1, 256), dtype=torch.float32)
    dh_gate_up_signs = torch.ones((256,), dtype=torch.int8)

    # Without DH args: 4 positional args.
    cuda_ext.swiglu_packed_fwht_i8(gate_up, signs, subspace_dim=128)
    assert recorded[-1][0] == "swiglu"
    assert len(recorded[-1][1]) == 4

    # With DH args: 6 positional args.
    cuda_ext.swiglu_packed_fwht_i8(
        gate_up, signs, subspace_dim=128, dh_out_signs=dh_gate_up_signs, dh_subspace_dim=128
    )
    assert recorded[-1][0] == "swiglu"
    assert len(recorded[-1][1]) == 6
    assert recorded[-1][1][4] is dh_gate_up_signs
    assert recorded[-1][1][5] == 128


def test_prebuilt_core_asset_name_and_downloader(tmp_path, monkeypatch) -> None:
    import hashlib
    import io
    import types
    import urllib.request
    from mate.cuda_ext import _build

    monkeypatch.setattr(_build.torch.version, "cuda", "12.8")
    monkeypatch.setattr(_build.torch, "__version__", "2.7.0+cu128")
    asset = _build._prebuilt_core_asset_name(version="0.2.0")
    assert asset is not None
    assert asset.startswith("mate_cuda_ext_core-0.2.0-cp")
    assert "torch2.7-cu128" in asset

    # Respect MATE_CUDA_NO_PREBUILT=1
    monkeypatch.setenv("MATE_CUDA_NO_PREBUILT", "1")
    assert _build._try_download_prebuilt_core(tmp_path, {"src_hash": "x"}) is None
    monkeypatch.delenv("MATE_CUDA_NO_PREBUILT")

    payload = b"M" * 8192
    good_sha = hashlib.sha256(payload).hexdigest()
    bad_sha = "0" * 64

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self.status = 200
            self._buf = io.BytesIO(body)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    # SHA-256 mismatch must reject cleanly and leave no stray binary
    def _fake_urlopen_bad(req, timeout=20):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        return _FakeResp(f"{bad_sha}  {asset}\n".encode() if url.endswith(".sha256") else payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen_bad)
    assert _build._try_download_prebuilt_core(tmp_path / "bad", {"src_hash": "x"}) is None
    assert not (tmp_path / "bad" / _build._CORE_EXT_FILENAME).exists()

    # Valid SHA-256 downloads atomically, loads module, and writes mate_cuda_meta.json
    sentinel = types.SimpleNamespace(ok=True)

    def _fake_urlopen_good(req, timeout=20):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        return _FakeResp(f"{good_sha}  {asset}\n".encode() if url.endswith(".sha256") else payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen_good)
    monkeypatch.setattr(_build, "_load_so_module", lambda path, module_name: sentinel)
    out_dir = tmp_path / "good"
    mod = _build._try_download_prebuilt_core(out_dir, {"src_hash": "abc"})
    assert mod is sentinel
    assert (out_dir / _build._CORE_EXT_FILENAME).is_file()
    assert (out_dir / "mate_cuda_meta.json").is_file()
