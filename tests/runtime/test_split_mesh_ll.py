# SPDX-License-Identifier: BSD-3-Clause
"""Run the LL sender's real classification and weight bookkeeping on the CPU."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


def test_ll_forwarding_uses_logical_groups(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("LL sender test requires a C++17 compiler")
    kernels = Path(__file__).resolve().parents[2] / "csrc/kernels"
    sender = kernels / "dispatch/low_latency/device/dispatch_server_dedup_send.h"
    methods = cpp_functions(sender.read_text(encoding="utf-8"), "SendWithDedup", "Classify")
    (tmp_path / "sender.inc").write_text(methods, encoding="utf-8")
    source = tmp_path / "sender.cpp"
    source.write_text(
        r"""
#include "common/ep_server_order.h"
#include "dispatch/low_latency/common/comm_args.h"
#include "dispatch/low_latency/common/ep_memory_server_dedup_mode.h"
#include <cassert>
#include <initializer_list>
#define __aicore__
using namespace DispatchDedup;
enum class QuePosition { VECIN };
template<QuePosition, int> struct TQue {};
template<class T> struct Buffer {
    T values[32]{};
    void SetValue(unsigned i, T value) { values[i] = value; }
    T GetValue(unsigned i) { return values[i]; }
};
struct Sender {
    CommArgs* args_;
    uint32_t count_ = 1, start_ = 0, localExperts_ = 1, k_ = 0, directCount_ = 0;
    Buffer<uint32_t> routeIds_, sourceMasks_, directTasks_, firstHopMasks_, serverState_;
    Buffer<float> routeWeights_, sourceWeights_;
    uint32_t sent = 0, direct = 0, relay = 0;
    uint32_t CalTokenSendExpertCnt(uint32_t, uint32_t) { return 0; }
    void SendPacket(TQue<QuePosition::VECIN, 1>&, uint32_t, uint32_t k, uint32_t expert, uint32_t, uint32_t mask) {
        assert(routeIds_.GetValue(k) == expert && !(sent & (1U << k)));
        sent |= 1U << k;
        if (mask) relay |= mask;
        else direct |= 1U << k;
    }
    #include "sender.inc"
};

int main() {
    static_assert(!EpServerDedupEnabled(32) && EpServerDedupEnabled(33));
    static CommArgs args{};
    auto check = [&](int world, std::initializer_list<unsigned> targets,
                     unsigned direct, unsigned relay, unsigned sent) {
        args.rankSize = world;
        Sender s{&args};
        for (auto peer : targets) {
            s.routeIds_.SetValue(s.k_, peer);
            s.routeWeights_.SetValue(s.k_, (s.k_ + 1) / 16.0f);
            ++s.k_;
        }
        TQue<QuePosition::VECIN, 1> input;
        s.SendWithDedup(input);
        assert(s.direct == direct && s.relay == relay && s.sent == sent);
        assert(s.sourceMasks_.GetValue(0) == sent);
        for (unsigned k = 0; k < s.k_; ++k)
            if (sent & (1U << k))
                assert(s.sourceWeights_.GetValue(k) == ((direct & (1U << k)) ? s.routeWeights_.GetValue(k) : 1.f));
    };
    // Two routes to the same remote logical group share one first hop, even on different hosts.
    check(16, {9, 8}, 0, 3, 1);
    check(16, {9, 0}, 3, 0, 3);
    check(32, {9, 16, 8, 17, 0, 1}, 0b110000, 0b001111, 0b110011);
    check(256, {249, 248}, 0, 3, 1);
    args.rank = 255;
    check(256, {249, 248, 0, 1}, 3, 12, 7);
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "sender"
    subprocess.run([compiler, "-std=c++17", "-I", str(kernels), str(source), "-o", str(binary)], check=True, timeout=60)
    subprocess.run([str(binary)], check=True, timeout=30)
