//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
//===----------------------------------------------------------------------===//
//
// Tx8beInProcCompile — tx8be 后端进程内编译驱动
//
// 两个入口，最终汇聚到 compilerModelImpl():
//   * compileTx8beModuleInProc(ModuleOp, ...) — 调用方持有 module
//     (通常来自 Python)。直接编译，无需序列化。
//   * compileTx8beModuleInProc(OwningOpRef&, ...) — 调用方以
//     OwningOpRef 持有 module。
//
//===----------------------------------------------------------------------===//
#pragma once

#include <string>
#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"

namespace tx_torch_mlir {

// options 格式: " chip_num=8 codegen_path=./codegen mark_level=1 "
// inputBins / outputBins: golden compute 的输入/输出 bin 文件列表，
//   空列表表示无参考数据 (与 fast_codegen=1 效果一致)。
// fastCodegen: 0 = 完整 pipeline 含 golden; 1 = 跳过 golden (默认);
//   2 = 仅 golden，不做 codegen。
//
// 返回 0 表示成功，非 0 表示失败。
int compileTx8beModuleInProc(mlir::ModuleOp module, const std::string &options = "", int fastCodegen = 1,
                             const std::vector<std::string> &inputBins = {},
                             const std::vector<std::string> &outputBins = {});

int compileTx8beModuleInProc(mlir::OwningOpRef<mlir::ModuleOp> &module, const std::string &options = "",
                             int fastCodegen = 0, const std::vector<std::string> &inputBins = {},
                             const std::vector<std::string> &outputBins = {});

} // namespace tx_torch_mlir
