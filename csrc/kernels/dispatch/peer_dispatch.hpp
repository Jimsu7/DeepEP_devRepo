// SPDX-License-Identifier: BSD-3-Clause
#pragma once

__aicore__ inline uint64_t PeerQueueState(uint32_t peer)
{
    auto* info = aclshmemi_udma_qp_info_fetch();
    const uint32_t slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
    auto* ctx = aclshmemi_udma_get_qp_ctx(info, slot, 0U);
    if (!ctx || !ctx->state_addr) {
        aclshmemi_kernel_abort("Missing Dispatch peer QP0");
        trap();
        return 0U;
    }
    return ctx->state_addr;
}

// SDK endpoint aliases can make different peers refer to one physical SQ.
// Move the entire alias set to the serial worker if it spans multiple owners.
__aicore__ inline bool OwnsDispatchPeer(const DeepepSecondaryState& s, const DispatchTiling& t, uint32_t peer)
{
    if (peer == s.rank) return false;
    const uint32_t owner = ascend_deepep::PeerOwner(t.peer_routes, peer);
    if (owner == ascend_deepep::kClosPeerOwner) {
        if (s.core != owner) return false;
        PeerQueueState(peer);  // Empty peers still send the ready SO on QP0.
        return true;
    }
    if (s.core != owner && s.core != ascend_deepep::kClosPeerOwner) return false;
    const uint64_t state = PeerQueueState(peer);
    for (uint32_t other = 0; other < s.world; ++other) {
        if (other == s.rank || ascend_deepep::PeerOwner(t.peer_routes, other) == owner) continue;
        if (PeerQueueState(other) == state) return s.core == ascend_deepep::kClosPeerOwner;
    }
    return s.core == owner;
}

// Notify's two columns are disjoint row ranges. In the dynamic protocol the
// assigned worker drains both on QP0, which is admitted for every remote peer.
// This keeps expert indices, gateway selection and cached handles unchanged.
template <bool Profile>
__aicore__ inline void DispatchPeerTasks(DeepepPrimaryState& p, const DispatchTiling& t, GM_ADDR forward,
                                         GM_ADDR counts, TBuf<QuePosition::VECCALC>& copy,
                                         TBuf<QuePosition::VECCALC>& slots, __ubuf__ uint8_t* wqe)
{
    auto& s = *p.secondary;
    auto records = slots.Get<uint32_t>();
    auto* directory = reinterpret_cast<__gm__ uint32_t*>(p.clos_peer_table + 64U);
    for (uint32_t peer = 0; peer < s.world; ++peer) {
        if (!OwnsDispatchPeer(s, t, peer)) continue;
        // Even empty destinations need an epoch handshake and a final notification.
        EnsureDeepepPeerAddress(s, peer);
        p.fm_context = 0;
        for (uint32_t phase = 0; phase < 2U; ++phase) {
            NativeLoad(records, directory + (phase * s.world + peer) * 4U, 4U);
            const uint32_t first = records.GetValue(0U), n = records.GetValue(1U);
            const uint32_t second = records.GetValue(2U), m = records.GetValue(3U);
            IssueFmPrimaryPlanRange(p, peer, first, n, wqe, records);
            IssueFmPrimaryPlanRange(p, peer, second, m, wqe, records);
        }
        PublishFmSourceReady(s, peer, wqe);
        FinishFmRows(s, peer, wqe);
        aclshmemx_udma_qp_quiet(peer, 0U);
        if (!ascend_deepep::HasRelayStage(s.rank, peer, t.dedup_group_size)) PublishPeerDone(s, peer, copy);
    }

    // Publish every primary before waiting on foreign sources. A gateway only
    // relays within its logical dedup group; the actual link can still be Clos.
    if (t.dedup_group_size == 1U) return;
    const uint32_t first = s.rank / t.dedup_group_size * t.dedup_group_size;
    for (uint32_t peer = first; peer < first + t.dedup_group_size && peer < s.world; ++peer) {
        if (!OwnsDispatchPeer(s, t, peer)) continue;
        s.fm_context = 0;
        ForwardPeer<Profile, false>(s, t, forward, counts, copy, slots, wqe, peer);
    }
}
