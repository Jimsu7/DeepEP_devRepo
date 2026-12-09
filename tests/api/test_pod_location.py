"""Check the CPU-only DCMI Pod location query without an NPU driver."""

import ctypes
import json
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
