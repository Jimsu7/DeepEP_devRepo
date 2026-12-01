"""Pre-session SHMEM RootInfo discovery, without an NPU."""

import ctypes
import hashlib
from importlib.machinery import EXTENSION_SUFFIXES
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from deep_ep import _machine, _native
from tests.api.test_machine_selection import driver_v2_topology


@pytest.mark.parametrize("fault", ["empty", "oversize", "no_nul", "sdk_error"])
def test_invalid_sdk_response(fault):
    prototype = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_char), ctypes.POINTER(ctypes.c_size_t)
    )
    devices = []

    @prototype
    def get_root(physical, output, size):
        devices.append(physical)
        if fault == "sdk_error":
            return -7
        if fault == "empty":
            size[0] = 0
        if fault == "no_nul":
            size[0] = 2
            ctypes.memmove(output, b"{}X", 3)
        return 0

    with pytest.raises((RuntimeError, ValueError), match="RootInfo length|returned -7"):
        _native._query_sdk_rootinfo(SimpleNamespace(topo_addr_info_get=get_root), 3)
    assert devices == [3]


@pytest.mark.parametrize("failure", ["helper", "timeout", "invalid_json", "explicit_missing"])
def test_probe_failures_do_not_fall_back_to_board(monkeypatch, tmp_path, failure):
    missing = tmp_path / "missing.json"
    monkeypatch.setattr(_machine, "Path", lambda path: missing if path == "/etc/hccl_rootinfo.json" else Path(path))
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("failed probes cannot select by board"))
    monkeypatch.setattr(_machine, "__file__", str(tmp_path / "_machine.py"))
    (tmp_path / "_build_info.json").write_text("{}")

    def run(*args, **kwargs):
        assert failure != "explicit_missing"
        assert kwargs["timeout"] > 0
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])
        return subprocess.CompletedProcess(args[0], 1 if failure == "helper" else 0, b"invalid", b"bad bundle")

    monkeypatch.setattr(_machine.subprocess, "run", run)
    with pytest.raises(
        (ValueError, RuntimeError, subprocess.TimeoutExpired),
        match="explicit rootinfo is missing|bad bundle|Expecting value|timed out",
    ):
        _machine.detect_physical(0, missing if failure == "explicit_missing" else None)


def test_source_only_and_missing_wheel_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(_machine, "__file__", str(tmp_path / "_machine.py"))
    assert _machine.sdk_rootinfo(0) is None
    (tmp_path / ("_C" + EXTENSION_SUFFIXES[0])).touch()
    shutil.copy2(_native.__file__, tmp_path / "_native.py")
    with pytest.raises(RuntimeError, match="_build_info.json"):
        _machine.sdk_rootinfo(0)


def test_verified_sdk_supplies_asymmetric_mesh_rootinfo(monkeypatch, tmp_path):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if sys.platform != "linux" or not cc:
        pytest.skip("a Linux C compiler is required for the SHMEM probe library")

    # Simulate the product's partially active Mesh domain. Neither a rootinfo
    # file nor a board query can help this invocation select the backend.
    root, topo = driver_v2_topology("mesh_clos")
    topo["edge_list"].pop(0)
    topo["edge_count"] -= 1
    driver = tmp_path / "driver.json"
    driver.write_text(json.dumps(topo))
    root["topo_file_path"] = str(driver)
    raw = (json.dumps(root) + " " * 4096).encode()

    package = tmp_path / "pkg"
    bundle = package / ".libs"
    bundle.mkdir(parents=True)
    shutil.copy2(_native.__file__, package / "_native.py")
    monkeypatch.setattr(_machine, "__file__", str(package / "_machine.py"))
    missing = tmp_path / "missing.json"
    monkeypatch.setattr(_machine, "Path", lambda path: missing if path == "/etc/hccl_rootinfo.json" else Path(path))
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("SDK evidence needs no board rule"))

    # This real C ABI checks the buffer capacity and reports the length.
    # SDK log output on stdout must never contaminate the JSON.
    probe = """
        typedef __SIZE_TYPE__ size_t;
        extern long write(int, const void*, size_t);
        int topo_addr_info_get(int physical, char *out, size_t *size) {
            const char json[] = JSON_TEXT;
            if (physical != 0 || *size < sizeof(json)) return -1;
            __builtin_memcpy(out, json, sizeof(json));
            *size = sizeof(json) - 1;
            write(1, "SDK diagnostic", 14);
            return 0;
        }
    """.replace("JSON_TEXT", json.dumps(raw.decode()))
    hashes = {}
    for name in _native._SHMEM_LIBRARIES:
        path = bundle / name
        source = probe if name == "libshmem.so" else "int fixture(void) { return 0; }"
        subprocess.run(
            [cc, "-shared", "-fPIC", "-nostdlib", "-x", "c", "-", "-o", path], input=source.encode(), check=True
        )
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = package / "_build_info.json"
    manifest.write_text(json.dumps({"shmem_runtime": hashes}))

    selection = _machine.detect_physical(0)
    assert selection["source"] == "shmem_sdk"
    assert selection["machine_type"] == "mesh_clos"
    assert selection["rootinfo_sha256"] == hashlib.sha256(raw).hexdigest()
    assert selection["mesh_ht_layout_error"]
    assert "board" not in selection

    # A corrupt bundle is a hard failure. A verified older SDK without
    # the C entry point is a supported absence and can use legacy rules.
    shutil.copyfile(bundle / "libshmem_utils.so", bundle / "libshmem.so")
    with pytest.raises(RuntimeError, match="Bundled SHMEM checksum mismatch"):
        _machine.detect_physical(0)
    hashes["libshmem.so"] = hashes["libshmem_utils.so"]
    manifest.write_text(json.dumps({"shmem_runtime": hashes}))
    assert _machine.sdk_rootinfo(0) is None
