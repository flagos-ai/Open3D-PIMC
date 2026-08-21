// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "l1_workspace.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace runtime::rcs2 {

std::mutex L1Workspace::mutex_;
std::unordered_map<uintptr_t, std::unique_ptr<L1Workspace>> L1Workspace::shared_;

L1Workspace::L1Workspace(uint64_t initial_size) {
    if (initial_size > 0) {
        reserve(initial_size);
    }
}

L1Workspace::~L1Workspace() {
    if (size_ > 0) {
        txDeviceLocalFree((int64_t *)addr_, 0, MAX_DIE_NUM);
    }
    for (auto &r : retired_) {
        txDeviceLocalFree((int64_t *)r.addr, 0, MAX_DIE_NUM);
    }
}

void L1Workspace::reserve(uint64_t required_size) {
    if (required_size <= size_) return;

    uint64_t new_addr[MAX_TILE_NUM] = {0};
    if (txDeviceLocalMalloc((int64_t *)new_addr, required_size, 0, MAX_DIE_NUM) != 0) {
        fprintf(stderr, "L1Workspace: failed to grow to 0x%lx bytes\n", required_size);
        exit(-1);
    }

    if (size_ > 0) {
        RetiredAlloc retired;
        memcpy(retired.addr, addr_, sizeof(addr_));
        retired.size = size_;
        retired_.push_back(retired);
    }

    memcpy(addr_, new_addr, sizeof(addr_));
    size_ = required_size;
}

void L1Workspace::sync(txStream_t stream) {
    txStreamSynchronize(stream);
    for (auto &r : retired_) {
        txDeviceLocalFree((int64_t *)r.addr, 0, MAX_DIE_NUM);
    }
    retired_.clear();
}

L1Workspace *L1Workspace::getForStream(txStream_t stream) {
    auto key = reinterpret_cast<uintptr_t>(stream);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = shared_.find(key);
    if (it != shared_.end()) {
        return it->second.get();
    }
    auto ws = std::make_unique<L1Workspace>();
    auto *ptr = ws.get();
    shared_[key] = std::move(ws);
    return ptr;
}

}  // namespace runtime::rcs2