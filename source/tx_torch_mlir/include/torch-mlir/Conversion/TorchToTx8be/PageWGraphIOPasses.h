//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
//===- PageWGraphIOPasses.h - PageW graph input/output passes -------------===//
//
// Declarations for the passes that adjust how tx8be ops connect to a function's
// graph inputs and outputs. Implemented in
// lib/Conversion/TorchToTx8be/PageWGraphIOPasses.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef TORCHMLIR_CONVERSION_TORCHTOTX8BE_PAGEWGRAPHIOPASSES_H
#define TORCHMLIR_CONVERSION_TORCHTOTX8BE_PAGEWGRAPHIOPASSES_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
namespace torch {

/// Redirect a handled op's chained input operand back to the original graph
/// input. Currently handles tx8be::PageWOp; extensible to more op types.
std::unique_ptr<OperationPass<func::FuncOp>> createRedirectPageWInputPass();

/// Append a handled op's results to the graph output tuple. Currently handles
/// tx8be::PageWOp; extensible to more op types.
std::unique_ptr<OperationPass<func::FuncOp>> createExposePageWOutputPass();

} // namespace torch
} // namespace mlir

#endif // TORCHMLIR_CONVERSION_TORCHTOTX8BE_PAGEWGRAPHIOPASSES_H
