//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#ifndef TORCHMLIR_DIALECT_TX8BE_IR_TX8BE_OPS_H
#define TORCHMLIR_DIALECT_TX8BE_IR_TX8BE_OPS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beDialect.h.inc"
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beEunms.h.inc"
#include "torch-mlir/Interfaces/ShapeInferenceOpInterface.h"
#define GET_ATTRDEF_CLASSES
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beAttrs.h.inc"
#define GET_OP_CLASSES
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beOps.h.inc"

namespace mlir {
// OpSet level supported by onnx-mlir
// static constexpr int CURRENT_ONNX_OPSET = 20;
class TokenType : public mlir::Type::TypeBase<TokenType, Type, TypeStorage> {
public:
  using Base::Base;
};

} // namespace mlir

#endif //TORCHMLIR_DIALECT_TX8BE_IR_TX8BE_OPS_H
