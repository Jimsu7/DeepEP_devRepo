// SPDX-License-Identifier: BSD-3-Clause
// Scheduling and ordering assertions only. No NPU, SHMEM, or data movement.
#include "kernels/combine/tiling.hpp"
#include <cassert>
#include <vector>

using namespace ascend_deepep;
using CombineTiling = PutCombineTiling;
using GM_ADDR = uint8_t*;
#define __aicore__
#define __ubuf__

template <class T>
struct GlobalTensor {
    std::vector<T> values;
    T GetValue(uint64_t index) const
    {
        return values.at(index);
    }
};
template <class T>
struct LocalTensor {
    template <class U>
    LocalTensor<U> ReinterpretCast() const
    {
        return {};
    }
};
template <bool>
struct Trace {};
#include "helpers.inc"

namespace {
constexpr uint32_t kReducers = combine_config::kAivCores - 8U;
CombineTiling t;
uint32_t worker, tail, pending, expected_slot;
std::vector<uint32_t> sent, ready;

void WaitReduceDone(GM_ADDR, const CombineTiling&, uint32_t index, uint32_t reducers, LocalTensor<int32_t>)
{
    tail = index % t.chunks_per_group;
    assert(reducers == kReducers && index < t.total_chunk_num);
    assert(ReduceDoneEpoch(t, index) == (tail + 1) * (t.rank_num / t.group_size));
}

void SendPartial(GM_ADDR, GM_ADDR, GlobalTensor<int32_t>&, const CombineTiling&, uint32_t peer, uint32_t first,
                 uint32_t last, LocalTensor<uint8_t>, uint8_t*, Trace<false>&, uint32_t)
{
    assert(!pending && last == first + 1 && SoWindowEnd(t, first) == tail);
    assert(worker == (peer == t.rank_id ? 7U : PeerOwner(t.peer_routes, peer)));
    assert(!ready.at(peer * t.chunks_per_group + tail));
    ++sent.at(peer * t.chunks_per_group + first);
    if (peer != t.rank_id && !IsMeshPeer(t.peer_routes, peer)) {
        assert(worker == kClosPeerOwner);
        pending = peer + 1;
    }
}

void aclshmemx_udma_qp_quiet(uint32_t peer, uint32_t qp)
{
    assert(pending == peer + 1 && qp == 0);
    pending = 0;
}

uint32_t Flag(GM_ADDR, uint32_t slot)
{
    assert(slot < t.control_slot_num);
    return slot;
}

void StoreFlag(uint32_t slot, LocalTensor<uint64_t>, uint32_t epoch)
{
    assert(worker == 7 && slot == SelfCopyDoneSlot(t, t.rank_id % 8) && epoch == tail + 1);
    ++ready.at(t.rank_id * t.chunks_per_group + tail);
}

bool CrossSoRequired(const CombineTiling&, uint32_t, uint32_t, uint32_t)
{
    assert(false && "dynamic receivers do not use legacy parity owners");
    return false;
}

void WaitCompletionFlags(GM_ADDR, uint32_t slot, uint32_t lanes, LocalTensor<uint64_t>)
{
    assert(slot == expected_slot && lanes == 1);
    expected_slot = UINT32_MAX;
}

void PublishLocalMteFlag(uint32_t slot, uint32_t peer, uint32_t rank, LocalTensor<uint64_t>);
#include "schedule.inc"

void PublishLocalMteFlag(uint32_t slot, uint32_t peer, uint32_t rank, LocalTensor<uint64_t>)
{
    assert(!pending && rank == t.rank_id && peer != rank && worker == PeerOwner(t.peer_routes, peer));
    // The destination must poll exactly the one lane the sender published, even for empty windows.
    auto receiver = t;
    receiver.rank_id = peer;
    expected_slot = slot;
    WaitGatewayWindow(nullptr, receiver, rank, tail, {});
    assert(expected_slot == UINT32_MAX);
    ++ready.at(peer * t.chunks_per_group + tail);
}

void Check(uint32_t world, uint32_t rank, uint32_t tokens)
{
    t = MakeCombineTiling(rank, world, tokens, 6, 1, 1, 256, 128);
    t.peer_routes.enabled = 1;
    t.num_cross_put_cores = 0;
    const uint32_t chunks = t.chunks_per_group;
    sent.assign(world * chunks, 0);
    ready.assign(world * chunks, 0);
    GlobalTensor<int32_t> forward, ranges;
    // Split an eight-rank group, interleave two groups, then vary the row across larger worlds.
    auto mesh = [world](uint32_t p) { return world == 8 ? p / 4 : p % (world == 16 ? 2 : 3); };
    for (uint32_t peer = 0; peer < world; ++peer) {
        if (peer != rank && mesh(peer) == mesh(rank)) t.peer_routes.mesh[peer / 32] |= 1U << (peer % 32);
        for (int32_t chunk = 0; chunk < int32_t(chunks); ++chunk) {
            const bool nonempty = (peer + rank) % 7 && (peer + rank + chunk) % 2;
            ranges.values.insert(ranges.values.end(), {chunk, chunk + nonempty});
        }
    }
    Trace<false> trace;
    for (worker = 0; worker < combine_config::kAivCores; ++worker) {
        tail = UINT32_MAX;
        ReturnByPeer(nullptr, nullptr, forward, ranges, t, worker, kReducers, {}, {}, nullptr, trace);
        assert(!pending);
    }
    for (uint32_t i = 0; i < world * chunks; ++i) {
        assert(sent[i] == uint32_t(ranges.values[2 * i + 1] - ranges.values[2 * i]));
        assert(ready[i] == (i % chunks == SoWindowEnd(t, i % chunks)));
    }
}
}  // namespace

int main()
{
    for (uint32_t world = 2; world <= 512; world *= 2)
        for (uint32_t rank = 0; rank < world; ++rank)
            for (uint32_t tokens : {1U, 3U, 256U, 257U, 512U, 513U, 1024U, 2049U, 8192U}) Check(world, rank, tokens);
}
