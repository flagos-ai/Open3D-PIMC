// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "boot_param.h"
#include "tx_runtime.h"

namespace runtime::rcs2 {

class L1Workspace {
public:
    L1Workspace() = default;
    explicit L1Workspace(uint64_t initial_size);
    ~L1Workspace();

    // Ensure at least `required_size` bytes per tile.
    //
    // If the current allocation is sufficient, this is a no-op.
    // If growth is needed, the OLD allocation is NOT freed — it is moved to
    // a retired list. Call sync() to free retired allocations after the
    // stream has caught up.
    void reserve(uint64_t required_size);

    // Synchronize the stream and free all retired allocations.
    void sync(txStream_t stream);

    const uint64_t* addr() const { return addr_; }
    uint64_t size() const { return size_; }

    // Return the shared workspace for `stream`.  All engines launched on the
    // same stream share the same workspace, avoiding redundant L1 allocations.
    // Engines on different streams get independent workspaces.
    static L1Workspace* getForStream(txStream_t stream);

    L1Workspace(const L1Workspace&) = delete;
    L1Workspace& operator=(const L1Workspace&) = delete;

private:
    uint64_t addr_[MAX_TILE_NUM] = {0};
    uint64_t size_ = 0;

    struct RetiredAlloc {
        uint64_t addr[MAX_TILE_NUM];
        uint64_t size;
    };
    std::vector<RetiredAlloc> retired_;

    static std::mutex mutex_;
    static std::unordered_map<uintptr_t, std::unique_ptr<L1Workspace>> shared_;
};

}  // namespace runtime::rcs2