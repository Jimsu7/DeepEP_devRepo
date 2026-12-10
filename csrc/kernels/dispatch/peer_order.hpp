// Copyright (c) 2026, Lu Lu
// Modified by huangxiaolan 2026

#pragma once
#include <cstdint>
#include "../udma_layout.hpp"

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
#define SCALE_CLOS_INLINE __aicore__ inline
#else
#define SCALE_CLOS_INLINE inline
#endif

namespace ascend_deepep::scale_clos {
// Only peers in this logical group need a placement override.
SCALE_CLOS_INLINE bool UsesClos(uint32_t rank, uint32_t peer, uint32_t cross_host_lanes)
{
    return rank / 8U != peer / 8U || (cross_host_lanes & (1U << (peer % 8U)));
}
SCALE_CLOS_INLINE uint32_t ActiveOwners(uint32_t world, uint32_t cross_host_lanes)
{
    // With multiple logical groups each owner has at least one remote peer.
    return world > 8U ? 0xffU : cross_host_lanes;
}
SCALE_CLOS_INLINE bool UseFanout(uint32_t world, uint32_t cross_host_lanes)
{
    return world == 64U && !cross_host_lanes;
}
SCALE_CLOS_INLINE uint32_t PhysicalQp(uint32_t rank, uint32_t peer, uint32_t owner, uint32_t qp)
{
    // A split group still uses QP0 for forwarding. Keep primary writes on separate SQs.
    return rank / 8U == peer / 8U ? udma_layout::kSplitPeerQp + qp : udma_layout::CrossQp(owner, qp);
}

// An unsplit EP8 can give all idle Clos workers to local expansion.
SCALE_CLOS_INLINE uint32_t Qp1Workers(uint32_t)
{
    return 8U;
}
SCALE_CLOS_INLINE uint32_t LocalFirst(uint32_t world, uint32_t cross_host_lanes = 0U)
{
    return world == 8U && !cross_host_lanes ? 7U : 16U + Qp1Workers(world);
}
SCALE_CLOS_INLINE uint32_t LocalWorkers(uint32_t world, uint32_t cross_host_lanes = 0U)
{
    return 32U - LocalFirst(world, cross_host_lanes);
}
SCALE_CLOS_INLINE uint32_t LocalForwardWorkers(uint32_t world, uint32_t cross_host_lanes = 0U)
{
    return LocalWorkers(world, cross_host_lanes);
}
// Rotate remainders by the global CSR offset, keeping total work balanced
// even when the eight source ranges have very different lengths.
SCALE_CLOS_INLINE void SplitLocalForwardRange(uint32_t world, uint32_t core, uint32_t begin, uint32_t end,
                                              uint32_t& first, uint32_t& last, uint32_t cross_host_lanes = 0U)
{
    const uint32_t workers = LocalForwardWorkers(world, cross_host_lanes);
    const uint32_t worker = core - LocalFirst(world, cross_host_lanes);
    const uint32_t count = end - begin, whole = count / workers, remainder = count % workers;
    const uint32_t rotated = (worker + workers - begin % workers) % workers;
    first = begin + rotated * whole + (rotated < remainder ? rotated : remainder);
    last = first + whole + (rotated < remainder ? 1U : 0U);
}
// One fixed order per EP size: balanced four-server windows through EP64,
// and eight-server mesh_clos stages above it. Start at the next server; callers
// filter each peer without changing ownership or the QP0/QP1 split.
SCALE_CLOS_INLINE uint32_t Peer(uint32_t rank, uint32_t world, uint32_t owner, uint32_t index)
{
    // Source local ranks 0..3 submit intra-mesh_clos first, 4..7 cross-mesh_clos first.
    // Every eight-visit window stays in one mesh_clos; owner/SQ identity is unchanged.
    // EP128 visits two pods; EP256 visits four (XOR stage 0,1,2,3).
    if (world >= 128U) {
        const uint32_t mesh_clos = rank / 64U ^ (rank % 8U) / 4U ^ index / 8U;
        return mesh_clos * 64U + ((rank / 8U + 1U + index % 8U) % 8U) * 8U + owner;
    }
    // One/two-server groups have no 32-rank mesh_clos to XOR. Enumerate each
    // logical group once, including the one containing the sender.
    if (world < 32U) {
        const uint32_t servers = (world + 7U) / 8U;
        return ((rank / 8U + 1U + index) % servers) * 8U + owner;
    }
    return ((rank / 32U) ^ (index / 4U)) * 32U + ((rank / 8U + 1U + index % 4U) % 4U) * 8U + owner;
}
}  // namespace ascend_deepep::scale_clos
#undef SCALE_CLOS_INLINE
