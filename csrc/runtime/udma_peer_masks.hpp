// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
#include "kernels/common.hpp"
#include "kernels/udma_layout.hpp"

namespace deepep::udma_admission {
inline constexpr uint64_t PeerMask(uint32_t rank, uint32_t peer, uint32_t world, uint32_t cross_host_lanes = 0)
{
    uint64_t mask = first_hit_schedule::CombineQpMask(rank, peer, world);
    if (rank / 8U != peer / 8U) {
        // Dispatch owns each destination lane's pair; admission is symmetric.
        mask |= uint64_t{3} << (2U * (peer % 8U));
        mask |= uint64_t{3} << (2U * (rank % 8U));
    } else if (cross_host_lanes & (1U << (peer % 8U))) {
        mask |= uint64_t{3} << ascend_deepep::udma_layout::kSplitPeerQp;
    }
    return mask;
}
static_assert(ascend_deepep::udma_layout::kQpCount == 32U);
}  // namespace deepep::udma_admission
