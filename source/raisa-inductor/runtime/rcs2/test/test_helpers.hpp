// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "engine.hpp"
#include "tensor.h"

struct TestContext {
    const char* current_test = nullptr;
    bool any_failed = false;
    bool this_test_failed = false;
};

extern TestContext g_test_ctx;

float f16_to_fp32_software(uint16_t h);

class DeviceBuffer {
public:
    DeviceBuffer(size_t size) {
        txError_t rc = txMalloc(&ptr_, size);
        if (rc != TX_SUCCESS || ptr_ == nullptr) {
            std::fprintf(stderr, "[%s] devMalloc(%zu) failed: rc=%d ptr=%p\n", g_test_ctx.current_test, size,
                         static_cast<int>(rc), ptr_);
            g_test_ctx.any_failed = true;
            g_test_ctx.this_test_failed = true;
        }
    }

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            txError_t rc = txFree(ptr_);
            if (rc != TX_SUCCESS) {
                std::fprintf(stderr, "[%s] devFree warning: rc=%d\n", g_test_ctx.current_test, static_cast<int>(rc));
            }
        }
    }

    void* get() const noexcept { return ptr_; }
    void* release() noexcept {
        void* p = ptr_;
        ptr_ = nullptr;
        return p;
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) = delete;
    DeviceBuffer& operator=(DeviceBuffer&&) = delete;

private:
    void* ptr_ = nullptr;
};

class Stream {
public:
    Stream() {
        txError_t rc = txStreamCreate(&handle_);
        if (rc != TX_SUCCESS || handle_ == nullptr) {
            std::fprintf(stderr, "[%s] txStreamCreate failed: rc=%d handle=%p\n", g_test_ctx.current_test,
                         static_cast<int>(rc), handle_);
            g_test_ctx.any_failed = true;
            g_test_ctx.this_test_failed = true;
        }
    }

    ~Stream() {
        if (handle_ != nullptr) {
            txStreamDestroy(handle_);
        }
    }

    txStream_t get() const noexcept { return handle_; }
    txStream_t release() noexcept {
        txStream_t h = handle_;
        handle_ = nullptr;
        return h;
    }

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&&) = delete;
    Stream& operator=(Stream&&) = delete;

private:
    txStream_t handle_ = nullptr;
};

#define RCS_CHECK(cond, fmt, ...)                                                                                    \
    do {                                                                                                             \
        if (!(cond)) {                                                                                               \
            std::fprintf(stderr, "[%s][%s:%d] CHECK failed: " fmt "\n", g_test_ctx.current_test, __FILE__, __LINE__, \
                         ##__VA_ARGS__);                                                                             \
            g_test_ctx.any_failed = true;                                                                            \
            g_test_ctx.this_test_failed = true;                                                                      \
            goto cleanup;                                                                                            \
        }                                                                                                            \
    } while (0)

#define RCS_CHECK_RC(expr)                                                                                       \
    do {                                                                                                         \
        txError_t _rc_ = (expr);                                                                                 \
        if (_rc_ != TX_SUCCESS) {                                                                                \
            std::fprintf(stderr, "[%s][%s:%d] CHECK_RC failed: rc=%d (%s)\n", g_test_ctx.current_test, __FILE__, \
                         __LINE__, static_cast<int>(_rc_), #expr);                                               \
            g_test_ctx.any_failed = true;                                                                        \
            g_test_ctx.this_test_failed = true;                                                                  \
            goto cleanup;                                                                                        \
        }                                                                                                        \
    } while (0)

#define RCS_EXPECT_NEAR_FP16(got, ref, tol)                                                         \
    do {                                                                                            \
        float _got_ = (got);                                                                        \
        float _ref_ = (ref);                                                                        \
        float _diff_ = _got_ - _ref_;                                                               \
        if (_diff_ < 0) _diff_ = -_diff_;                                                           \
        float _tol_ = static_cast<float>(tol);                                                      \
        if (_diff_ > _tol_) {                                                                       \
            std::fprintf(stderr,                                                                    \
                         "[%s][%s:%d] FP16 mismatch: got=%f ref=%f "                                \
                         "diff=%f tol=%f\n",                                                        \
                         g_test_ctx.current_test, __FILE__, __LINE__, _got_, _ref_, _diff_, _tol_); \
            g_test_ctx.any_failed = true;                                                           \
            g_test_ctx.this_test_failed = true;                                                     \
        }                                                                                           \
    } while (0)
