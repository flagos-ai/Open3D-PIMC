//===----------------------------------------------------------------------===//
//
// Copyright (C) 2023 Tsingmicro Technologies Inc.  All rights reserved.
//
//===----------------------------------------------------------------------===//
#ifndef TX8BE_SHAPEINFERENCEOPINTERFACE
#define TX8BE_SHAPEINFERENCEOPINTERFACE
include "mlir/IR/Interfaces.td"

def ShapeInferenceOpInterface : OpInterface<"ShapeInferenceOpInterface"> {
  
  let cppNamespace = "::tx8be_mlir";
  
  let description = [{
  }];
  let methods = [
    InterfaceMethod<
    [{}],
    "mlir::LogicalResult",
    "inferShapes",
    (ins "DynamicShapeParam&":$shapeParam)
    >,
    InterfaceMethod<
    [{}],
    "mlir::LogicalResult",
    "inferLayout",
    (ins)
    >,
  ];
}
#endif
