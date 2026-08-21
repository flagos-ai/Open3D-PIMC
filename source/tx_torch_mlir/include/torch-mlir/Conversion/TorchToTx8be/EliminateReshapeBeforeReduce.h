//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
//===- EliminateReshapeBeforeReduce.h - reshape->reduce elimination -------===//
//
// Declaration for the pass that eliminates a squeeze/unsqueeze reshape feeding
// a reduce-class graph output (ArgMax / Reduce / ReduceOr / All / Any).
// Implemented in lib/Conversion/TorchToTx8be/EliminateReshapeBeforeReduce.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef TORCHMLIR_CONVERSION_TORCHTOTX8BE_ELIMINATERESHAPEBEFOREREDUCE_H
#define TORCHMLIR_CONVERSION_TORCHTOTX8BE_ELIMINATERESHAPEBEFOREREDUCE_H

#include <memory>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace torch {

/// Eliminate a size-1-only reshape feeding a `Reduce -> Tuple -> Output`
/// graph-output chain, rebuilding the reduce op (and the downstream output
/// types) on the reshape's input. Handles the reduce-class ops listed in the
/// pass implementation's allow-list (ArgMax, Reduce, ReduceOr, All, Any).
std::unique_ptr<OperationPass<func::FuncOp>> createEliminateReshapeBeforeReducePass();

} // namespace torch
} // namespace mlir

#endif // TORCHMLIR_CONVERSION_TORCHTOTX8BE_ELIMINATERESHAPEBEFOREREDUCE_H
