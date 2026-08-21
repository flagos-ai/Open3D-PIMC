// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "test_helpers.hpp"

using runtime::rcs2::Engine;

TestContext g_test_ctx;

float f16_to_fp32_software(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t mant = (h & 0x03FFu);

    uint32_t f32_bits = 0;

    if (exp == 0) {
        if (mant != 0) {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f32_bits = sign | (exp << 23) | (mant << 13);
        } else {
            f32_bits = sign;
        }
    } else if (exp == 31) {
        f32_bits = sign | (0xFFu << 23) | (mant << 13);
    } else {
        f32_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float result;
    std::memcpy(&result, &f32_bits, sizeof(float));
    return result;
}

static void test_memcpy_round_trip() {
    g_test_ctx.current_test = "test_memcpy_round_trip";
    g_test_ctx.this_test_failed = false;
    std::printf("[ RUN  ] %s\n", g_test_ctx.current_test);

    constexpr size_t N = 256;

    // All declarations up-front: RCS_CHECK / RCS_CHECK_RC use `goto cleanup`,
    // which would otherwise jump over non-trivial initializers.
    DeviceBuffer dev(N);
    std::vector<uint8_t> host(N, 0xAB);
    std::vector<uint8_t> back(N, 0);

    RCS_CHECK(dev.get() != nullptr, "devMalloc returned null");
    RCS_CHECK_RC(txMemcpy(dev.get(), host.data(), N, txMemcpyHostToDevice));
    RCS_CHECK_RC(txMemcpy(back.data(), dev.get(), N, txMemcpyDeviceToHost));

    for (size_t i = 0; i < N; ++i) {
        if (back[i] != host[i]) {
            std::fprintf(stderr, "[%s] byte %zu: got 0x%02x expected 0x%02x\n", g_test_ctx.current_test, i, back[i],
                         host[i]);
            g_test_ctx.any_failed = true;
            g_test_ctx.this_test_failed = true;
            goto cleanup;
        }
    }

cleanup:
    std::printf("[ %s ] %s\n", g_test_ctx.this_test_failed ? "FAIL" : "OK  ", g_test_ctx.current_test);
}

static void test_kernel_launch_add(Engine& engine) {
    g_test_ctx.current_test = "test_kernel_launch_add";
    g_test_ctx.this_test_failed = false;
    std::printf("[ RUN  ] %s\n", g_test_ctx.current_test);

    constexpr size_t N_ELEMS = 2 * 4;
    constexpr size_t N_BYTES = N_ELEMS * sizeof(uint16_t);

    // All declarations up-front: see note in test_memcpy_round_trip.
    DeviceBuffer in0_dev(N_BYTES);
    DeviceBuffer in1_dev(N_BYTES);
    DeviceBuffer out_dev(N_BYTES);
    std::vector<uint8_t> in0_cpu(N_BYTES, 0);
    std::vector<uint8_t> in1_cpu(N_BYTES, 0);
    Stream stream;
    std::vector<uint8_t> back(N_BYTES, 0);
    txTensor_t in0_t = {2, {2, 4}, Fmt_FP16, 0};
    txTensor_t in1_t = {2, {2, 4}, Fmt_FP16, 0};
    txTensor_t out_t = {2, {2, 4}, Fmt_FP16, 0};

    RCS_CHECK(in0_dev.get() != nullptr, "in0_dev null");
    RCS_CHECK(in1_dev.get() != nullptr, "in1_dev null");
    RCS_CHECK(out_dev.get() != nullptr, "out_dev null");

    for (size_t i = 0; i < N_ELEMS; ++i) {
        reinterpret_cast<uint16_t*>(in0_cpu.data())[i] = static_cast<uint16_t>((15u << 10) | (std::rand() & 0x3FFu));
        reinterpret_cast<uint16_t*>(in1_cpu.data())[i] = static_cast<uint16_t>((15u << 10) | (std::rand() & 0x3FFu));
    }
    RCS_CHECK_RC(txMemcpy(in0_dev.get(), in0_cpu.data(), N_BYTES, txMemcpyHostToDevice));
    RCS_CHECK_RC(txMemcpy(in1_dev.get(), in1_cpu.data(), N_BYTES, txMemcpyHostToDevice));
    RCS_CHECK(stream.get() != nullptr, "txStreamCreate returned null");

    in0_t.addr = reinterpret_cast<uint64_t>(in0_dev.get());
    in1_t.addr = reinterpret_cast<uint64_t>(in1_dev.get());
    out_t.addr = reinterpret_cast<uint64_t>(out_dev.get());
    RCS_CHECK_RC(engine.launch({in0_t, in1_t}, {out_t}, stream.get()));

    RCS_CHECK_RC(txMemcpy(back.data(), out_dev.get(), N_BYTES, txMemcpyDeviceToHost));

    for (size_t i = 0; i < N_ELEMS; ++i) {
        float ref = f16_to_fp32_software(reinterpret_cast<uint16_t*>(in0_cpu.data())[i]) +
                    f16_to_fp32_software(reinterpret_cast<uint16_t*>(in1_cpu.data())[i]);
        float got = f16_to_fp32_software(reinterpret_cast<uint16_t*>(back.data())[i]);
        RCS_EXPECT_NEAR_FP16(got, ref, 5e-3f);
    }

cleanup:
    std::printf("[ %s ] %s\n", g_test_ctx.this_test_failed ? "FAIL" : "OK  ", g_test_ctx.current_test);
}

int main() {
    std::srand(0xC0FFEEu);

    std::filesystem::path abs_path = std::filesystem::absolute(__FILE__);
    const std::string model_path = abs_path.parent_path().string() + "/artifact-add/";

    // load base-module by user
    txModule_t base_module;
    std::string module_file = model_path + "/librcs2_oplib.so";
    auto [data, size] = Engine::readFileToBuffer(module_file.c_str());
    txError_t err = txModuleLoad(&base_module, data.get(), size);
    if (err != TX_SUCCESS) {
        std::fprintf(stderr, "Load module failed %s\n", module_file.c_str());
        return -1;
    }

    Engine engine(model_path);

    test_memcpy_round_trip();
    test_kernel_launch_add(engine);

    txModuleUnload(base_module);

    if (g_test_ctx.any_failed) {
        std::fprintf(stderr, "Engine test FAILED\n");
        return 1;
    }
    std::printf("Engine test passed\n");
    return 0;
}
