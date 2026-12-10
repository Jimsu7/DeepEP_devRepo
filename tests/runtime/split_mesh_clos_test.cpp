// SPDX-License-Identifier: BSD-3-Clause
#include "kernels/dispatch/peer_order.hpp"
#include "kernels/dispatch/tiling.hpp"
#include <algorithm>
#include <cassert>
#include <string>
#include <vector>

namespace {
using namespace ascend_deepep;
using namespace ascend_deepep::scale_clos;
using GM_ADDR = uint8_t*;
#define __aicore__
#define __gm__

// All expected completions have arrived. The real polling loop must consume each exactly once.
void WaitDispatchGeneration(uint64_t* flag, uint64_t generation, uint32_t, uint32_t, uint32_t)
{
    assert(generation == 42 && *flag == generation);
    *flag = 0;
}
namespace DispatchAggregatePacket {
constexpr uint32_t kPollBlocks = 32U;
uint32_t ReadyCount(GM_ADDR address, uint32_t count, uint64_t generation, int&)
{
    assert(count <= kPollBlocks);
    for (uint32_t i = 0; i < count; ++i)
        WaitDispatchGeneration(reinterpret_cast<uint64_t*>(address + i * 512 + 504), generation, 0, 0, 0);
    return count;
}
}  // namespace DispatchAggregatePacket
uint32_t GetBlockIdx()
{
    return 7;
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
void aclshmemi_kernel_abort(const char*, ...)
{
    assert(false);
}
void trap()
{
    assert(false);
}
enum class MemDsbT { DDR };
template <MemDsbT>
void DataSyncBarrier()
{
}
#include "receiver.inc"

void Check(const std::string& hosts)
{
    const uint32_t world = hosts.size();
    std::vector<uint32_t> masks(world);
    std::vector<std::vector<uint8_t>> sent(world, std::vector<uint8_t>(3 * world));
    for (uint32_t rank = 0; rank < world; ++rank) {
        auto& mask = masks[rank];
        for (uint32_t peer = 0; peer < world; ++peer) {
            if (rank / 8 == peer / 8 && hosts[rank] != hosts[peer]) mask |= 1U << (peer % 8);
        }
        const uint32_t first = LocalFirst(world, mask);
        assert(first == (world == 8 && !mask ? 7U : 24U) && first + LocalWorkers(world, mask) == 32);
        std::vector<uint8_t> assigned(67);
        for (uint32_t core = first; core < 32; ++core) {
            uint32_t begin, end;
            SplitLocalForwardRange(world, core, 13, 80, begin, end, mask);
            for (auto i = begin; i < end; ++i) ++assigned.at(i - 13);
        }
        assert(std::all_of(assigned.begin(), assigned.end(), [](auto n) { return n == 1; }));

        const uint32_t owners = ActiveOwners(world, mask);
        assert(owners == (world > 8 ? 0xffU : mask));
        for (uint32_t owner = 0; owner < 8; ++owner) {
            if (!(owners & (1U << owner))) continue;
            for (uint32_t i = 0; i < (world + 7) / 8; ++i) {
                const auto peer = Peer(rank, world, owner, i);
                assert(peer < world && peer % 8 == owner);
                if (!UsesClos(rank, peer, mask)) continue;
                for (uint32_t qp = 0; qp < 2; ++qp) {
                    const uint32_t base = peer / 8 == rank / 8 ? 16U : 2 * owner;
                    assert(PhysicalQp(rank, peer, owner, qp) == base + qp);
                    ++sent[peer][qp * world + rank];
                }
            }
        }
        for (uint32_t peer = 0; peer < world; ++peer) {
            const bool same_group = rank / 8 == peer / 8;
            const bool clos = !same_group || hosts[rank] != hosts[peer];
            assert(UsesClos(rank, peer, mask) == clos);
            assert(sent[peer][rank] == clos && sent[peer][world + rank] == clos);
            // The original forwarding phase still publishes its own completion for each group peer.
            if (same_group && rank != peer) ++sent[peer][2 * world + rank];
        }
    }
    std::vector<uint64_t> workspace((3 * world + 1) * 64);
    for (uint32_t rank = 0; rank < world; ++rank) {
        // EP64's fanout buffer holds 16 owner ACKs and two ready words per Clos peer.
        const auto peers = std::count(sent[rank].begin(), sent[rank].begin() + world, 1);
        assert(UseFanout(world, masks[rank]) == (world == 64 && 16 + 2 * peers <= 128));
        DispatchTiling t{};
        t.world = world;
        t.rank = rank;
        t.generation = 42;
        t.done = 512;
        t.cross_host_lanes = masks[rank];
        for (uint32_t slot = 0; slot < 3 * world; ++slot)
            workspace[(slot + 1) * 64 + 63] = sent[rank][slot] * t.generation;
        int scratch = 0;
        WaitDispatchIncoming(reinterpret_cast<GM_ADDR>(workspace.data()), t, scratch);
        assert(std::all_of(workspace.begin(), workspace.end(), [](auto n) { return n == 0; }));
    }
}
}  // namespace

int main()
{
    Check("AAAABBBB");
    Check("ABABABABABABABAB");
    Check("AAAAABCCDDDDDDDD");
    Check(std::string(63, 'A') + 'B');
    for (uint32_t world = 2; world <= 512; world *= 2) {
        std::string hosts(world, 'A');
        Check(hosts);
        for (uint32_t rank = 0; rank < world; ++rank) hosts[rank] = 'A' + rank % 8;
        Check(hosts);
    }
}
