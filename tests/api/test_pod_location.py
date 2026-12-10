"""Check the CPU-only DCMI Pod location query without an NPU driver."""

import ctypes
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from deep_ep import _machine


@pytest.mark.parametrize(
    "pod,server,returned_size,status,error",
    [
        (0, 0, 48, 0, None),
        (0x10002, 7, 48, 0, None),
        (0xFFFFFFFF, 2, 48, 0, "invalid Pod location"),
        (0, 0xFFFF, 48, 0, "invalid Pod location"),
        (0, 0x10000, 48, 0, "invalid Pod location"),
        (0, 0, 12, 0, "invalid Pod location"),
        (0, 0, 48, -3, "SPOD query returned -3"),
    ],
)
def test_dcmi_pod_location(monkeypatch, capsys, pod, server, returned_size, status, error):
    calls = []

    def map_device(physical, logical):
        assert physical == 6
        ctypes.cast(logical, ctypes.POINTER(ctypes.c_uint32))[0] = 2
        return 0

    def read(logical, main, sub, buffer, size):
        length = ctypes.cast(size, ctypes.POINTER(ctypes.c_uint32))
        calls.append((logical, main, sub, length[0]))
        # Exercise the wire offsets independently of the Python structure.
        words = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_uint32))
        words[2], words[3] = pod, server
        length[0] = returned_size
        return status

    library = SimpleNamespace(
        dcmiv2_init=lambda: 0,
        dcmiv2_get_dev_id_by_chip_phy_id=map_device,
        dcmiv2_get_device_info=read,
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda _: library)
    monkeypatch.setattr(sys, "argv", [_machine.__file__, "--pod-location", "6"])
    if error is None:
        runpy.run_path(_machine.__file__, run_name="__main__")
        assert json.loads(capsys.readouterr().out) == [pod, server]
    else:
        with pytest.raises((ValueError, RuntimeError), match=error):
            runpy.run_path(_machine.__file__, run_name="__main__")
    assert calls == [(2, 12, 1, 48)]


@pytest.mark.parametrize("mode,logical", [("auto", 0), ("auto", 2), ("pod", 2)])
def test_cross_host_pod_maps_once_per_selection(monkeypatch, tmp_path, capsys, mode, logical):
    physical = 6
    calls = []

    def map_device(device, output):
        calls.append(("map", device))
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint32))[0] = logical
        return 0

    def read_board(device, output):
        calls.append(("board", device))
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint32))[0] = 0x03
        return 0

    def read_location(device, main, sub, output, size):
        calls.append(("location", device))
        info = ctypes.cast(output, ctypes.POINTER(_machine._SpodInfo)).contents
        info.super_pod_id, info.server_index = 3, 7
        return 0

    library = SimpleNamespace(
        dcmiv2_init=lambda: 0,
        dcmiv2_get_dev_id_by_chip_phy_id=map_device,
        dcmiv2_get_mainboard_id=read_board,
        dcmiv2_get_device_info=read_location,
    )

    # Run the actual helper entry points in-process so all driver calls can be counted.
    def run(argv, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", argv[1:])
            runpy.run_path(argv[1], run_name="__main__")
        return SimpleNamespace(stdout=capsys.readouterr().out)

    expected = {"machine_type": "mesh_clos", "source": "explicit"}
    if mode == "auto":
        expected.update(source="dcmi_board_rule", board=0x03, physical_device=physical)

    def gather(group, record):
        if isinstance(record, dict):
            assert record == {"selection": expected, "host": "A", "error": None, "allow_cross_host_mesh": True}
            return [record] * 8 + [{**record, "host": "B"}] * 8
        assert record == ((3, 7), None)
        return [record] * 8 + [((3, 11), None)] * 8

    monkeypatch.setattr(_machine, "Path", lambda p: tmp_path / "absent" if p == "/etc/hccl_rootinfo.json" else Path(p))
    monkeypatch.setattr(_machine, "physical_device", lambda: physical)
    monkeypatch.setattr(_machine, "host_identity", lambda: "A")
    monkeypatch.setattr(_machine, "gather_records", gather)
    monkeypatch.setattr(ctypes, "CDLL", lambda _: library)
    monkeypatch.setattr(_machine.subprocess, "run", run)
    assert _machine.select(mode, group=object()) == expected
    board_calls = [("board", logical)] if mode == "auto" else []
    assert calls == [("map", physical), *board_calls, ("location", logical)]
