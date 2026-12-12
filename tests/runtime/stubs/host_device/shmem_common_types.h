// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>

constexpr uint64_t ACLSHMEM_TRANSPORT_MTE = 1;
constexpr uint64_t ACLSHMEM_TRANSPORT_UDMA = 8;
struct aclshmem_device_host_state_t {
    int mype, npes;
    uint64_t* topo_list;
};
