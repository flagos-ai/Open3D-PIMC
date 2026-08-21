//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#ifndef TORCHMLIR_CONVERSION_TORCHTOTX8BE_TORCHTOTX8BE_H
#define TORCHMLIR_CONVERSION_TORCHTOTX8BE_TORCHTOTX8BE_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include <memory>

namespace mlir {
namespace torch {

/// Collect a set of legal/illegal ops for converting Torch operations to Tx8be
/// dialect.
void populateTorchToTx8beConversionLegalOps(ConversionTarget &target);

/// Collect a set of patterns to convert Torch operations to Tx8be dialect +
/// return the set of illegalOps
std::set<StringRef> populateTorchToTx8beConversionPatternsAndIllegalOps(
    TypeConverter &typeConverter, RewritePatternSet &patterns, int32_t chip_x,
    int32_t chip_y);

std::unique_ptr<OperationPass<func::FuncOp>>
createConvertTorchToTx8bePass(int tpSize, int32_t chipX, int32_t chipY);

std::unique_ptr<OperationPass<func::FuncOp>> createInsertTx8bePlaceholderPass();
} // namespace torch
} // namespace mlir

#endif // TORCHMLIR_CONVERSION_TORCHTOTX8BE_TORCHTOTX8BE_H