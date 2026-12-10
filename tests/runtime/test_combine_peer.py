# SPDX-License-Identifier: BSD-3-Clause
"""Run the device return schedule on the host with instrumented transfers."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest


def test_combine_peer_schedule(tmp_path):
    root = Path(__file__).resolve().parents[2]
    kernel = root / "csrc/kernels/combine/combine.cpp"
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not kernel.is_file() or not compiler:
        pytest.skip("Combine schedule test requires the source tree and a C++17 compiler")
    code = kernel.read_text(encoding="utf-8")

    def function(name):
        # Keep the real window boundaries, slot layout and peer loop. Only device I/O is stubbed.
        signature = rf"^(?:template <bool EnableTrace>\n)?__aicore__ inline \w+ {name}\("
        match = re.search(signature, code, re.MULTILINE)
        assert match, name
        return code[match.start() : code.index("\n}", match.end()) + 2] + "\n"

    helpers = ("ReduceDoneEpoch", "CrossCompletionSlot", "SelfCopyDoneSlot", "LogicalChunk", "SoWindowEnd")
    (tmp_path / "helpers.inc").write_text("".join(map(function, helpers)), encoding="utf-8")
    (tmp_path / "schedule.inc").write_text(function("ReturnByPeer") + function("WaitGatewayWindow"), encoding="utf-8")
    source = Path(__file__).with_name("combine_peer_test.cpp")
    binary = tmp_path / "combine_peer_test"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(root / "csrc"), "-I", str(tmp_path), str(source), "-o", str(binary)],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
