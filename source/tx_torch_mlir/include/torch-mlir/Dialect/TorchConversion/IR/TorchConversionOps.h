
#ifndef TORCHMLIR_DIALECT_TORCHCONVERSION_IR_TORCHOPS_H
#define TORCHMLIR_DIALECT_TORCHCONVERSION_IR_TORCHOPS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionDialect.h"

#define GET_OP_CLASSES
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h.inc"

#endif // TORCHMLIR_DIALECT_TORCHCONVERSION_IR_TORCHOPS_H