// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <json/json.h>

#include <string>
#include <vector>

#include "boot_param.h"
#include "l1_workspace.hpp"
#include "tensor.h"
#include "tx_runtime.h"

namespace runtime::rcs2 {

#define RCS_ASSERT(cond, fmt, ...)                                                        \
    while (!(cond)) {                                                                     \
        fprintf(stderr, "[%s][%d]: FAILED " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        exit(-1);                                                                         \
    }

struct KernelConfig {
    int num_dies;
    int num_tiles;
    int tile_per_die;
    std::string elf_file;
    std::string kernel_name;
    std::string task_type;

    // simt params
    dim3 grid = {0, 0, 0};
    dim3 block = {0, 0, 0};
};
// config infos from model_info.json
struct TensorConfig {
    txDataType_t dtype;
    LayoutMode layout;
    MemoryMode mem_mode;
};
struct TensorBootConfig {
    D_BootParamTensorInfo boot;
    TensorConfig config;
};

class Engine {
public:
    explicit Engine(const std::string &model_path);
    ~Engine();

    txError_t launchAsync(const std::vector<txTensor_t> &inputs, const std::vector<txTensor_t> &outputs,
                          txStream_t stream);
    txError_t launch(const std::vector<txTensor_t> &inputs, const std::vector<txTensor_t> &outputs, txStream_t stream);
    txError_t sync(txStream_t stream) const;

    void setWorkspace(L1Workspace *ws) { workspace_ = ws; }
    uint64_t l1ImmSize() const { return boot_head_.l1ImmSize; }

    bool emulated() const {
#ifdef USING_CMODEL
        return true;
#else
        return false;
#endif
    }

    static std::pair<std::unique_ptr<char[]>, size_t> readFileToBuffer(const char *filename);

private:
    // txStream_t stream_{nullptr};
    KernelConfig config_{0};
    D_BootParamHead boot_head_{0};
    std::vector<TensorBootConfig> inputs_;
    std::vector<TensorBootConfig> outputs_;
    std::vector<D_BootParamConstInfo> boot_constant_;
    std::string model_path_;
    struct ModuleInfo {
        txModule_t module;
        txFunction_t func;
    };
    ModuleInfo module_;

    // buffer for kernel launch
    uint8_t *launch_buffer_{nullptr};
    L1Workspace *workspace_ = nullptr;
    void initLaunchBuffer();

    void initialize(const std::string &model_path);
    Json::Value loadFromJson(const std::string &file);
    void loadBasicConfig(const Json::Value &root);
    void loadDynConfig(const Json::Value &root);

    txError_t loadKernelModule(const std::string &file, const std::string &kernel_name);
};

}  // namespace runtime::rcs2