// SPDX-License-Identifier: BSD-3-Clause
// Exercise the device loop and the receiver, without emulating data movement.
#include "kernels/dispatch/tiling.hpp"
#include <algorithm>
#include <cassert>
#include <string_view>
#include <vector>

using namespace ascend_deepep;
using GM_ADDR = uint8_t*;
#define __aicore__
#define __ubuf__
#define __gm__

namespace {
struct DeepepSecondaryState {
    uint32_t rank, world, core;
    uint64_t fm_context = 0;
};
struct DeepepPrimaryState {
    DeepepSecondaryState* secondary;
    uint64_t clos_peer_table, fm_context = 0;
};
enum class QuePosition { VECCALC };
struct Records {
    uint32_t* words;
    uint32_t GetValue(uint32_t i) const
    {
        return words[i];
    }
};
template <QuePosition>
struct TBuf {
    uint32_t words[4];
    template <class>
    Records Get()
    {
        return {words};
    }
};
using Buffer = TBuf<QuePosition::VECCALC>;
void NativeLoad(Records dst, const uint32_t* src, uint32_t n)
{
    assert(n == 4);
    std::copy_n(src, n, dst.words);
}

struct Queue {
    uint64_t state_addr;
    int writer = -1;
};
struct Transfer {
    uint32_t calls = 0, sends = 0, ready = 0, fences = 0, quiet = 0, relays = 0, done = 0, waits = 0;
};
std::vector<Queue> queues;
std::vector<Transfer> transfers;
uint32_t worker;
Queue* aclshmemi_udma_qp_info_fetch()
{
    return queues.data();
}
uint32_t aclshmemi_udma_compute_slot(uint32_t peer, uint32_t)
{
    return peer;
}
Queue* aclshmemi_udma_get_qp_ctx(Queue* data, uint32_t slot, uint32_t qp)
{
    assert(qp == 0);
    return data + slot;
}
void aclshmemi_kernel_abort(const char*, ...)
{
    assert(false);
}
void trap()
{
    assert(false);
}
void EnsureDeepepPeerAddress(DeepepSecondaryState& s, uint32_t peer)
{
    assert(s.rank != peer && worker == s.core && !transfers[peer].calls++);
    auto& owner = queues.at(queues[peer].state_addr - 1).writer;
    assert(owner == -1 || owner == int(worker));
    owner = int(worker);
}
void IssueFmPrimaryPlanRange(DeepepPrimaryState& p, uint32_t peer, uint32_t first, uint32_t n, GM_ADDR, Records rows)
{
    auto& tx = transfers[peer];
    assert(tx.calls == 1 && !tx.ready && tx.sends < 4);
    assert(first == peer * 4 + tx.sends && n == (peer % 5 ? tx.sends + 1 : 0));
    assert(!p.fm_context || p.fm_context == peer + 1);
    p.fm_context = peer + 1;
    std::fill_n(rows.words, 4, ~0U);  // The real WQE builder reuses the directory scratch.
    ++tx.sends;
}
void PublishFmSourceReady(DeepepSecondaryState&, uint32_t peer, GM_ADDR)
{
    assert(transfers[peer].sends == 4 && !transfers[peer].ready++);
}
void FinishFmRows(DeepepSecondaryState&, uint32_t peer, GM_ADDR)
{
    assert(transfers[peer].ready && !transfers[peer].fences++);
}
void aclshmemx_udma_qp_quiet(uint32_t peer, uint32_t qp)
{
    assert(qp == 0 && transfers[peer].fences && !transfers[peer].quiet++);
}
void PublishPeerDone(DeepepSecondaryState&, uint32_t peer, Buffer&)
{
    assert(transfers[peer].quiet && !transfers[peer].done++);
}
template <bool, bool Local>
void ForwardPeer(DeepepSecondaryState& s, const DispatchTiling&, GM_ADDR, GM_ADDR, Buffer& copy, Buffer&, GM_ADDR,
                 uint32_t peer)
{
    assert(!Local && !s.fm_context && !transfers[peer].relays++);
    s.fm_context = peer + 1;
    PublishPeerDone(s, peer, copy);
}
#include "kernels/dispatch/peer_dispatch.hpp"

uint32_t GetBlockIdx()
{
    return worker;
}
uint64_t GetSystemCycle()
{
    return 0;
}
constexpr uint64_t kDispatchCompletionTimeoutCycles = 1;
void PauseDispatchCompletionPoll()
{
    assert(false);
}
enum class MemDsbT { DDR };
template <MemDsbT>
void DataSyncBarrier()
{
}
namespace DispatchAggregatePacket {
constexpr uint32_t kPollBlocks = 32U;
uint32_t ReadyCount(GM_ADDR, uint32_t, uint64_t, Buffer&)
{
    assert(false);
    return 0;
}
}  // namespace DispatchAggregatePacket
uint32_t DispatchCompletionFlag(GM_ADDR, uint32_t, uint32_t peer, uint32_t lane)
{
    assert(lane == 2);
    return peer;
}
void WaitDispatchGeneration(uint32_t flag, uint64_t epoch, uint32_t rank, uint32_t peer, uint32_t lane)
{
    assert(worker == 7 && rank != peer && lane == 2 && flag == peer && epoch == 42 && !transfers[peer].waits++);
}
#include "wait.inc"

void Run(uint32_t world, uint32_t rank, uint32_t group, bool alias, std::string_view domains = {})
{
    DispatchTiling t{};
    t.world = world;
    t.rank = rank;
    t.generation = 42;
    t.dedup_group_size = group;
    t.peer_routes.enabled = 1;
    std::vector<uint32_t> directory(16 + 8 * world);
    queues.assign(world, {});
    transfers.assign(world, {});
    for (uint32_t peer = 0; peer < world; ++peer) {
        // Directed edges, including Mesh peers outside rank/8 and Clos peers inside.
        bool mesh = domains.empty() ? (peer + 2 * rank) % 3 == 0 : domains[rank] == domains[peer];
        if (rank != peer && mesh) t.peer_routes.mesh[peer / 32] |= 1U << (peer % 32);
        queues[peer].state_addr = alias ? 1 + peer % 5 : peer + 1;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t offset = 16 + ((i / 2) * world + peer) * 4 + (i % 2) * 2;
            directory[offset] = peer * 4 + i;
            directory[offset + 1] = peer % 5 ? i + 1 : 0;
        }
    }
    Buffer copy{}, slots{};
    uint8_t workspace = 0;
    for (worker = 0; worker < 8; ++worker) {
        DeepepSecondaryState s{rank, world, worker};
        DeepepPrimaryState p{&s, reinterpret_cast<uint64_t>(directory.data())};
        if (worker <= kClosPeerOwner) DispatchPeerTasks<false>(p, t, nullptr, nullptr, copy, slots, nullptr);
        WaitDispatchIncoming(&workspace, t, copy);
    }
    for (uint32_t peer = 0; peer < world; ++peer) {
        const auto& tx = transfers[peer];
        assert(tx.calls == (peer != rank) && tx.done == tx.calls && tx.waits == tx.calls);
        assert(tx.relays == (peer != rank && rank / group == peer / group));
        if (!alias && peer != rank) {
            assert(queues[peer].writer == int(PeerOwner(t.peer_routes, peer)));
            if (!domains.empty())
                assert((queues[peer].writer == int(kClosPeerOwner)) == (domains[rank] != domains[peer]));
        }
    }
}
}  // namespace

int main()
{
    for (std::string_view domains : {"AAAABBBB", "ABABABABABABABAB", "AAAAAAAABBBBBCCC"})
        for (uint32_t rank = 0; rank < domains.size(); ++rank)
            for (uint32_t group : {1U, 8U}) Run(domains.size(), rank, group, false, domains);
    for (uint32_t world = 2; world <= 512; world *= 2)
        for (uint32_t rank = 0; rank < world; ++rank)
            for (uint32_t group : {1U, 8U})
                for (bool alias : {true, false}) Run(world, rank, group, alias);
}
