//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Tx8beInProcCompile 实现
//===----------------------------------------------------------------------===//

#include "Tx8beInProcCompile.h"

#include <cstdlib>
#include <iostream>
#include <string>

#include "infra/common/AttrHelper.h"
#include "infra/common/Config.h"
#include "json_common.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "rcs/Compile.h"
#include "rcs/GraphCompute.h"
#include "rcs/InitAll.h"
#include "rcs1/CodeGen/CodegenUtils.h"
#include "rcs1/Common/CodeGenHelper.h"
#include "rcs1/Common/DevHelper.h"
#include "rcs1/Common/OpHelper.h"
#include "rcs1/Dialect/Tx8be/IR/Tx8beOps.h"
#include "rcs1/Rcs1Compile.h"
#include "rcs2/Rcs2Compile.h"

using namespace tx8be_mlir;
using namespace mlir;
using namespace tx8be;

namespace tx_torch_mlir {

namespace {

int32_t compilerModelImpl(mlir::OwningOpRef<mlir::ModuleOp> &module, mlir::MLIRContext &context,
                          const std::string &options, int fastCodegen, const std::vector<std::string> &inputBinsIn,
                          const std::vector<std::string> &outputBinsIn) {
  auto mconfig = rcs_common::getModuleConfig(module.get());
  // 保存 lowering 阶段的初始 option，编译结束后恢复，
  // 避免同一 module 多次 compile_in_memory 时 option 累加污染
  const std::string savedOriginalOption = mconfig.option;
  if (!options.empty()) {
    mconfig.option += options;
  }
  mconfig.fast_codegen = fastCodegen;

  mconfig.option += " --fast_codegen=" + std::to_string(fastCodegen);
  module.get()->setAttr(rcs_common::ModuleAttr::Option, mlir::StringAttr::get(&context, mconfig.option));
  mconfig = rcs_common::getModuleConfig(module.get());
  showModuleConfig(mconfig);

  rcs_common::baseJsonInfo jinfo = parseModuleInfoStage0(module, context);

  if (!fastCodegen || fastCodegen == 2) {
    std::vector<std::string> in_files = inputBinsIn;
    std::vector<std::string> out_files = outputBinsIn;

    std::string codegenDataPath = mconfig.codegenPath + (((mconfig.fast_mode & 0x2) != 0) ? "_data" : "");
    createRcsAgentDataDir(mconfig.codegenPath, codegenDataPath, mconfig);
    computeGolden(module, jinfo, in_files, out_files);

    if (fastCodegen == 2) {
      module.get()->setAttr(rcs_common::ModuleAttr::Option, mlir::StringAttr::get(&context, savedOriginalOption));
      return 0;
    }
  }

  int32_t ret = moduleCompileCodegen(module, context);
  if (ret != true) {
    llvm::errs() << "[Tx8beInProcCompile] moduleCompileCodegen failed (rc=" << ret << ")\n";
    module.get()->setAttr(rcs_common::ModuleAttr::Option, mlir::StringAttr::get(&context, savedOriginalOption));
    return -1;
  }

  auto chipType = rcs_common::getChipType(mconfig.chipName);
  if (chipType == rcs_common::RCS_CHIP_TYPE::BE_CHIP_RCS2) {
#ifndef BUILD_WITH_RCS1_ONLY
    rcs_mlir::rcs2::saveRcs2ModelInfoJson(jinfo, mconfig, mconfig.codegenPath);
#endif
    module.get()->setAttr(rcs_common::ModuleAttr::Option, mlir::StringAttr::get(&context, savedOriginalOption));
    // install-lib 成功返回 1，转换为调用方期望的 0
    return 0;
  } else if (chipType != rcs_common::RCS_CHIP_TYPE::BE_CHIP_RCS1) {
    llvm::errs() << "[Tx8beInProcCompile] unsupported chip type for " << mconfig.chipName << "\n";
    module.get()->setAttr(rcs_common::ModuleAttr::Option, mlir::StringAttr::get(&context, savedOriginalOption));
    return -1;
  }

  uint64_t immSize = getAttrInt(module.get(), rcs_common::ModuleAttr::ImmDdrSize, 2147483648);
  uint64_t paramsSize = getAttrInt(module.get(), rcs_common::ModuleAttr::ConstDdrSize, 0);

  for (int32_t i = 0; i < mconfig.tile.chip_num; i++) {
    jinfo.chipInfos[i].immSize = immSize;
    jinfo.chipInfos[i].paramsSize.emplace_back(paramsSize);
    if (mconfig.profiling) {
      rcs_common::inoutTensorInfo tensor;
      tensor.inplace = -1;
      tensor.dtype = 0;  // Fmt_INT8
      tensor.layout = 0; // LAYOUT_TENSOR
      tensor.shape = {10 * 1024 * 1024};
      jinfo.chipInfos[i].output.push_back(tensor);
      jinfo.chipInfos[i].outputSize.emplace_back(10 * 1024 * 1024);
    }
  }

  std::vector<int32_t> chipIds;
  if (module.get()->hasAttr(rcs_common::ModuleAttr::ChipIds)) {
    auto chipIdsAttr = module.get()->getAttrOfType<mlir::ArrayAttr>(rcs_common::ModuleAttr::ChipIds);
    for (int i = 0; i < (int)chipIdsAttr.size(); i++) {
      chipIds.push_back(mlir::cast<mlir::IntegerAttr>(chipIdsAttr[i]).getInt());
    }
  }
  tx8be_mlir::saveRcs1ModelInfoJson(jinfo, mconfig, mconfig.codegenPath);

  showModelDDRSize(jinfo, mconfig.show_mem);
  module.get()->setAttr(rcs_common::ModuleAttr::Option, mlir::StringAttr::get(&context, savedOriginalOption));
  return 0;
}

} // namespace

int compileTx8beModuleInProc(mlir::OwningOpRef<mlir::ModuleOp> &module, const std::string &options, int fastCodegen,
                             const std::vector<std::string> &inputBins, const std::vector<std::string> &outputBins) {
  if (!module) {
    llvm::errs() << "[Tx8beInProcCompile] empty module\n";
    return -1;
  }
  mlir::MLIRContext *context = module->getContext();
  // registerAllDialects 幂等，兼顾 dialect 已加载或新解析两种场景
  tx8be_mlir::registerAllDialects(*context);

  return compilerModelImpl(module, *context, options, fastCodegen, inputBins, outputBins);
}

int compileTx8beModuleInProc(mlir::ModuleOp module, const std::string &options, int fastCodegen,
                             const std::vector<std::string> &inputBins, const std::vector<std::string> &outputBins) {
  if (!module) {
    llvm::errs() << "[Tx8beInProcCompile] empty module\n";
    return -1;
  }
  mlir::MLIRContext *context = module.getContext();
  tx8be_mlir::registerAllDialects(*context);
  // DenseElementsAttr → DenseResourceAttr 转换，参照后端多图编译模式：
  // 在对原始 module clone 前执行一次，后续 clone 共享资源，降低多组编译的内存开销
  {
    mlir::OwningOpRef<mlir::ModuleOp> origRef(module);
    if (ConvertConstantAttrType(origRef, *context) != true) {
      llvm::errs() << "[Tx8beInProcCompile] ConvertConstantAttrType failed\n";
      (void)origRef.release();
      return -1;
    }
    (void)origRef.release();
  }
  // Clone 模块副本进行编译，每次调用使用独立副本，避免多次 compile_in_memory
  // 在同一模块上重复运行导致模块状态错乱而 segfault
  mlir::OwningOpRef<mlir::ModuleOp> ownedRef(module.clone());
  int result = compilerModelImpl(ownedRef, *context, options, fastCodegen, inputBins, outputBins);
  return result;
}

} // namespace tx_torch_mlir
