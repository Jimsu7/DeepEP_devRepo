// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

namespace ascend_deepep {
// One row of the directed QP0 graph, copied by value with the launch tiling.
// Logical deduplication groups and public expert indices stay in EP rank order.
struct PeerRoutes {
    uint32_t enabled = 0;
    uint32_t mesh[16]{};  // 512 ranks, the ElasticBuffer maximum.
};

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
#define DEEPEP_ROUTE_INLINE __aicore__ inline
#else
#define DEEPEP_ROUTE_INLINE inline constexpr
#endif

DEEPEP_ROUTE_INLINE bool IsMeshPeer(const PeerRoutes& routes, uint32_t peer)
{
    return (routes.mesh[peer / 32U] & (1U << (peer % 32U))) != 0U;
}

// AIV0..6 are available even on the smallest Dispatch and Combine schedules.
// Mesh peers are spread across workers. Clos peers share one worker because
// several QP0s can name the same SQ. Dispatch also checks Mesh SQ aliases.
constexpr uint32_t kClosPeerOwner = 6U;
DEEPEP_ROUTE_INLINE uint32_t PeerOwner(const PeerRoutes& routes, uint32_t peer)
{
    return IsMeshPeer(routes, peer) ? peer % kClosPeerOwner : kClosPeerOwner;
}

DEEPEP_ROUTE_INLINE bool HasRelayStage(uint32_t rank, uint32_t peer, uint32_t group_size)
{
    return rank != peer && rank / group_size == peer / group_size;
}
#undef DEEPEP_ROUTE_INLINE
}  // namespace ascend_deepep
