//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#include "torch-mlir/Conversion/Passes.h"

#include <cstdlib>
#include <cstring>

#include "PassDetail.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "torch-mlir/Conversion/TorchToTx8be/EliminateReshapeBeforeReduce.h"
#include "torch-mlir/Conversion/TorchToTx8be/PageWGraphIOPasses.h"
#include "torch-mlir/Conversion/TorchToTx8be/TorchToTx8be.h"
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h"

//===----------------------------------------------------------------------===//
// Pass registration
//===----------------------------------------------------------------------===//

namespace {
#define GEN_PASS_REGISTRATION
#include "torch-mlir/Conversion/Passes.h.inc"
} // end namespace

void mlir::torch::registerConversionPasses() { ::registerConversionPasses(); }

void mlir::torch::registerTorchConversionPasses() {
  mlir::PassPipelineRegistration<torch::Tx8beLoweringPipelineOptions>(
      "torch-to-tx8be-backend-pipeline", "Pipeline lowering torch to Tx8be backend contract.",
      TorchConversion::createTorchToTx8beBackendPipeline);
}

void mlir::torch::TorchConversion::createTorchToTx8beBackendPipeline(OpPassManager &pm,
                                                                     const Tx8beLoweringPipelineOptions &options) {
  pm.addNestedPass<func::FuncOp>(
      createConvertTorchToTx8bePass(options.tensorParallelSize, options.chipX, options.chipY));

  // Finish the type conversion from `torch` types to the types of the
  // Tx8be backend contract.
  pm.addPass(TorchConversion::createFuncBackendTypeConversionPass());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());

  // CSE pass after canonicalizer — controlled by
  // TORCH_MLIR_ENABLE_QUANT_OPTIMIZATION=1.
  const char *enableQuantOpt = getenv("TORCH_MLIR_ENABLE_QUANT_OPTIMIZATION");
  if (enableQuantOpt && strcmp(enableQuantOpt, "1") == 0) {
    pm.addNestedPass<func::FuncOp>(mlir::createCSEPass());
  }
  pm.addNestedPass<func::FuncOp>(TorchConversion::createFinalizingBackendTypeConversionPass());

  pm.addNestedPass<func::FuncOp>(createInsertTx8bePlaceholderPass());

  // Drop squeeze/unsqueeze reshapes that only feed a reduce-class graph output,
  // rebuilding the reduce op (and the output tuple types) on the reshape input.
  pm.addNestedPass<func::FuncOp>(createEliminateReshapeBeforeReducePass());

  // Redirect chained PageW inputs back to the original graph input (the
  // KV-cache placeholder), so every PageW reads from the graph input rather
  // than the output of a preceding PageW.
  pm.addNestedPass<func::FuncOp>(createRedirectPageWInputPass());

  // Expose every PageW output as a graph output by appending it to the output
  // tuple.
  pm.addNestedPass<func::FuncOp>(createExposePageWOutputPass());
}