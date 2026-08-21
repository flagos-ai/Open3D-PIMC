// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "engine.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>

#include "cmodel_base.h"

namespace runtime::rcs2 {

std::pair<std::unique_ptr<char[]>, size_t> Engine::readFileToBuffer(const char *filename) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    RCS_ASSERT(file, "Failed to open file: %s", filename);
    size_t size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    auto buffer = std::make_unique<char[]>(size);
    if (!file.read(buffer.get(), size)) {
        RCS_ASSERT(0, "Failed to read file: %s\n", filename);
    }
    return {std::move(buffer), size};
}

inline std::string joinPath(const std::string &base, const std::string &file) {
    if (base.empty()) return file;
    if (base.back() == '/' || base.back() == '\\') return base + file;
    return base + "/" + file;
}

static inline Json::Value parseJson(const std::string &filename) {
    std::ifstream file(filename);
    RCS_ASSERT(file.is_open(), "Open json failed %s", filename.c_str());
    Json::Value root;
    Json::CharReaderBuilder reader;
    std::string errs;
    if (!Json::parseFromStream(reader, file, &root, &errs)) {
        RCS_ASSERT(0, "Parse json failed");
    }
    return root;
}

Engine::Engine(const std::string &model_path) { initialize(model_path); }

void Engine::loadBasicConfig(const Json::Value &root) {
    config_.num_tiles = root["tile_num"].asInt();
    if (root.isMember("die_num")) {
        config_.num_dies = root["die_num"].asInt();
    }
    if (root.isMember("tile_per_die")) {
        config_.tile_per_die = root["tile_per_die"].asInt();
    }
    config_.task_type = root["task_type"].asString();
    RCS_ASSERT(root.isMember("kernel_param"), "Mising kernel_param field!");
    const Json::Value &kernelParam = root["kernel_param"];
    config_.kernel_name = kernelParam["kernel_name"].asString();
    RCS_ASSERT(!config_.kernel_name.empty(), "kernel name should not be empty.");
    config_.elf_file = kernelParam["elf_file"].asString();
    RCS_ASSERT(!config_.elf_file.empty(), "kernel elf should not be empty.");

    // parse simt grid and block info
    if (config_.task_type == "simt") {
        if (!kernelParam.isMember("grid_dim") || !kernelParam.isMember("block_dim")) {
            RCS_ASSERT(0, "Missing grid_dim/block_dim in kernelParam");
        }
        const Json::Value &grid_dim_array = kernelParam["grid_dim"];
        const Json::Value &block_dim_array = kernelParam["block_dim"];
        if (!grid_dim_array.isArray() || !block_dim_array.isArray()) {
            RCS_ASSERT(0, "grid_dim/block_dim should be an array");
        }
        if (grid_dim_array.empty() || block_dim_array.empty()) {
            RCS_ASSERT(0, "grid_dim/block_dim array cannot be empty");
        }
        config_.grid.x = grid_dim_array[0].asInt64();
        config_.grid.y = grid_dim_array[1].asInt64();
        config_.grid.z = grid_dim_array[2].asInt64();
        config_.block.x = block_dim_array[0].asInt64();
        config_.block.y = block_dim_array[1].asInt64();
        config_.block.z = block_dim_array[2].asInt64();
    }
}

void Engine::loadDynConfig(const Json::Value &root) {
    // parse io tensors
    const Json::Value &kernelParam = root["kernel_param"];
    auto parseIO = [&kernelParam](std::vector<TensorBootConfig> &tensor, const char *field) {
        for (uint32_t i = 0; i < tensor.size(); ++i) {
            auto &t = tensor[i];
            // boot param
            const auto &json_tensor = kernelParam[field][i];
            t.boot.dim = json_tensor["dim"].asInt64();
            for (int d = 0; d < t.boot.dim; ++d) {
                t.boot.shape[d] = json_tensor["shape"][d].asInt64();
            }

            // other config params
            t.config.dtype = static_cast<txDataType_t>(json_tensor["dtype"].asInt64());
            t.config.layout = static_cast<LayoutMode>(json_tensor["layout"].asInt64());
            t.config.mem_mode = static_cast<MemoryMode>(json_tensor["space"].asInt64());

            // malloc n3d memory
            if (t.config.mem_mode == MemoryMode::MEMORY_LOCAL_3D) {
                RCS_ASSERT(0, "n3d io is not supported now");
            }
        }
    };
    inputs_.resize(kernelParam["input_num"].asInt64());
    parseIO(inputs_, "input_tensor");
    outputs_.resize(kernelParam["output_num"].asInt64());
    parseIO(outputs_, "output_tensor");

    // parse head infos
    auto optionalFieldParse = [&kernelParam](const char *field) {
        if (kernelParam.isMember(field)) {
            return kernelParam[field].asUInt64();
        }
        return (uint64_t)0;
    };
    boot_head_.inputNum = inputs_.size();
    boot_head_.outputNum = outputs_.size();
    boot_head_.paramNum = optionalFieldParse("param_num");
    boot_head_.maxLen = sizeof(D_BootParamHead) +
                        sizeof(D_BootParamTensorInfo) * (boot_head_.inputNum + boot_head_.outputNum) +
                        sizeof(D_BootParamConstInfo) * boot_head_.paramNum;
    boot_head_.bootType = 0;
    // RCS_ASSERT(boot_head_.maxLen <= 1900, "boot maxlen must <=1900");

    boot_head_.l1ImmSize = optionalFieldParse("l1_imm_size");

    boot_head_.gmemImmSize = optionalFieldParse("gmem_imm_size");
    if (boot_head_.gmemImmSize > 0) {
        txMalloc((void **)(&boot_head_.gmemImmAddr), boot_head_.gmemImmSize);
    }

    if (boot_head_.outputNum > 0) {
        txMalloc((void **)(&boot_head_.outputShapeAddr), sizeof(D_BootParamTensorInfo) * boot_head_.outputNum);
    }

    // parse param
    boot_constant_.resize(boot_head_.paramNum);
    for (uint32_t i = 0; i < boot_head_.paramNum; ++i) {
        boot_constant_[i].paramSize = kernelParam["param_size"][i].asInt64();
        boot_constant_[i].paramL1Size = kernelParam["param_l1_size"][i].asInt64();
        boot_constant_[i].paramHash = kernelParam["param_hash"][i].asUInt64();

        if (boot_constant_[i].paramSize <= 0 || boot_constant_[i].paramL1Size <= 0) continue;

        std::string filename = joinPath(model_path_, kernelParam["param_file"][i].asString());
        auto [data, size] = readFileToBuffer(filename.c_str());
        txMalloc((void **)(&boot_constant_[i].addrGmem), size);
        txMemcpy((void *)boot_constant_[i].addrGmem, data.get(), size, txMemcpyHostToDevice);
    }
}

Json::Value Engine::loadFromJson(const std::string &file) {
    auto root = parseJson(file);
    loadBasicConfig(root);
    loadDynConfig(root);
    return root;
}

txError_t Engine::loadKernelModule(const std::string &file, const std::string &kernel_name) {
    auto [data, size] = readFileToBuffer(file.c_str());
    if (data == nullptr) {
        fprintf(stderr, "get a nullptr module while loading %s\n", file.c_str());
        return TX_ERROR_MODULE_LOAD_FAILED;
    }
    auto ret = txModuleLoad(&module_.module, data.get(), size);
    if (ret == TX_SUCCESS && !kernel_name.empty()) {
        ret = txModuleGetFunction(&module_.func, module_.module, kernel_name.c_str());
    }
    return ret;
}

void Engine::initLaunchBuffer() {
    launch_buffer_ = reinterpret_cast<uint8_t *>(malloc(boot_head_.maxLen));
    uint8_t *data = launch_buffer_;
    // launch buffer: head + input_bootparam + output_bootparam + const_bootparam
    memcpy(data, &boot_head_, sizeof(boot_head_));
    data += sizeof(boot_head_);

    // the adresses of inputs need setted while kernel launching with the real
    // addrs now they are invalid values.
    for (const auto &iter : inputs_) {
        memcpy(data, &iter.boot, sizeof(D_BootParamTensorInfo));
        data += sizeof(iter.boot);
    }

    // adds of outputs need be setted while kernel launching with the real adds.
    // now they are invalid values.
    for (const auto &iter : outputs_) {
        memcpy(data, &iter.boot, sizeof(D_BootParamTensorInfo));
        data += sizeof(iter.boot);
    }

    // const param infos
    memcpy(data, boot_constant_.data(), boot_constant_.size() * sizeof(D_BootParamConstInfo));
}
void Engine::initialize(const std::string &model_path) {
    std::filesystem::path abs_path = std::filesystem::absolute(model_path);
    std::string abs_model_path = abs_path.string();
    std::string json_file;
    if (std::filesystem::is_directory(abs_model_path)) {
        json_file = abs_model_path + "/model_info.json";
        model_path_ = abs_model_path;
    } else {
        json_file = abs_model_path;
        model_path_ = abs_path.parent_path().string();
    }

    auto root = loadFromJson(json_file);

    // malloc buffer for kernel launch
    initLaunchBuffer();

    // TODO: unload base module multi times will cause error
    // RCS_ASSERT(loadKernelModule(model_path + "/librcs2_oplib.so", "") == TX_SUCCESS, "load librcs2_oplib.so failed");
    {
        const std::string base_module = model_path + "/librcs2_oplib.so";
        auto [data, size] = readFileToBuffer(base_module.c_str());
        if (data == nullptr) {
            fprintf(stderr, "get a nullptr module while loading %s\n", base_module.c_str());
            RCS_ASSERT(0, "load module failed");
        }
        txModule_t kmodule;
        RCS_ASSERT(txModuleLoad(&kmodule, data.get(), size) == TX_SUCCESS, "load module %s failed",
                   base_module.c_str());
    }
    // load kernel
    RCS_ASSERT(loadKernelModule(model_path + "/" + config_.elf_file, config_.kernel_name) == TX_SUCCESS,
               "load kernel module failed %s", config_.elf_file.c_str());

#ifdef USING_CMODEL
    setSpikeLogDebug(0, 1);  // set 0 to 1 for debug
    setTileNumPerChipForCModel(config_.num_tiles);
    setSpikeNeMode(SPIKE_NE_MODE_ONEDNN);
    // setSpikeNCCLog(true);
#endif

    // TODO: actually, it is no need to set device here
    // the device will be setted by user
    uint32_t dev_id = -1;
    txGetDevice(&dev_id);
    txSetDevice(dev_id);
}

Engine::~Engine() {
    // You can not reset the device, it may be occupied by other services.
    // Just release device memory
    if (boot_head_.gmemImmSize > 0) {
        txFree(reinterpret_cast<void *>(boot_head_.gmemImmAddr));
    }

    if (boot_head_.outputNum > 0) {
        txFree(reinterpret_cast<void *>(boot_head_.outputShapeAddr));
    }

    for (auto &iter : boot_constant_) {
        if (iter.paramSize > 0 && iter.paramL1Size > 0) {
            txFree(reinterpret_cast<void *>(iter.addrGmem));
        }
    }

    // TODO: unload base module, now unload base module multi times will cause error

    // unload kernel modules
    txModuleUnload(module_.module);

    if (launch_buffer_) {
        free(launch_buffer_);
    }
}

txError_t Engine::launchAsync(const std::vector<txTensor_t> &inputs, const std::vector<txTensor_t> &outputs,
                              txStream_t stream) {
    // Ensure L1 scratch is available and update launch buffer head
    if (!workspace_) {
        workspace_ = L1Workspace::getForStream(stream);
    }
    workspace_->reserve(boot_head_.l1ImmSize);
    D_BootParamHead *head = reinterpret_cast<D_BootParamHead *>(launch_buffer_);
    memcpy(head->l1ImmAddr, workspace_->addr(), sizeof(head->l1ImmAddr));

    // setup adds of inputs and outputs
    uint8_t *data = launch_buffer_ + sizeof(D_BootParamHead);
    auto setupIO = [&data](const std::vector<txTensor_t> &tensors, const std::vector<TensorBootConfig> &configs,
                           const char *prefix) {
        for (size_t i = 0; i < tensors.size(); ++i) {
            auto info = reinterpret_cast<D_BootParamTensorInfo *>(data);
            info->gaddr = tensors[i].addr;
            RCS_ASSERT(configs[i].config.mem_mode == MEMORY_LPDDR || configs[i].config.mem_mode == MEMORY_GLOBAL_3D,
                       "[%s %lu] only support gmem or g3d inputs or ouputs now", prefix, i);
            RCS_ASSERT(tensors[i].dim == info->dim, "[%s %lu] incoming dim does not match the compiled dim: %lu vs %lu",
                       prefix, i, tensors[i].dim, info->dim);
            RCS_ASSERT(tensors[i].dtype == configs[i].config.dtype,
                       "[%s %lu] incoming dtype does not match the compiled dtype: %d vs %d", prefix, i,
                       tensors[i].dtype, configs[i].config.dtype);
            for (uint32_t d = 0; d < info->dim; ++d) {
                RCS_ASSERT(info->shape[d] == tensors[i].shape[d],
                           "[%s %lu] incoming shape does not match the compiled shape at %u "
                           "dim: %lu vs %lu",
                           prefix, i, d, info->shape[d], tensors[i].shape[d]);
            }
            data += sizeof(D_BootParamTensorInfo);
        }
    };
    setupIO(inputs, inputs_, "input");
    setupIO(outputs, outputs_, "output");

    if (config_.task_type == "simt") {
        return txLaunchKernel(module_.func, config_.grid, config_.block, launch_buffer_, boot_head_.maxLen, 0, stream);
    } else {
        return txLaunchKernelSimd(module_.func, config_.num_tiles, 0, launch_buffer_, boot_head_.maxLen, stream);
    }
    return TX_ERROR_LAUNCH_KERNEL_FAILED;
}

txError_t Engine::launch(const std::vector<txTensor_t> &inputs, const std::vector<txTensor_t> &outputs,
                         txStream_t stream) {
    RCS_ASSERT(launchAsync(inputs, outputs, stream) == TX_SUCCESS, "kernel launch failed");
    return sync(stream);
}
txError_t Engine::sync(txStream_t stream) const {
    if (workspace_) {
        // release retired l1 memory
        workspace_->sync(stream);
    }
    return txStreamSynchronize(stream);
}

}  // namespace runtime::rcs2