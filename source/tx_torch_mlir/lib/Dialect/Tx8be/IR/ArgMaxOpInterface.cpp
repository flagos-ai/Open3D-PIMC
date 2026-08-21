//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beOps.h"

using namespace tx8be_mlir;
using namespace mlir;

LogicalResult tx8be::ArgMaxOp::inferLayout() {
    // auto def = getValidDefiningOp(getInput());
    // assert(def->hasAttr("layout_str"));
    // assert(getOperation()->hasAttr("layout_str"));
    // auto inputLayout  = def->getAttrOfType<StringAttr>("layout_str").str();
    // auto outputLayout = getOperation()->getAttrOfType<StringAttr>("layout_str").str();

    // if (isCNNLayout(inputLayout) && (inputLayout != outputLayout)) {
    //     assert(outputLayout.size() == 4);
    //     auto originDim = outputLayout[getDim()];
    //     auto newDim    = inputLayout.find(originDim);
    //     auto newAttr   = mlir::IntegerAttr::get(mlir::IntegerType::get(getContext(), 64), newDim);
    //     setDimAttr(newAttr);
    // }
    // if (getOutput().getType().getRank() > 2) {
    //     getOperation()->setAttr("layout_str", def->getAttr("layout_str"));
    // }

    // // set mem_layout
    // if (def->hasAttr("dev_info")) {
    //     setDevInfoWithLayout(getContext(), getOperation(), outputLayout, false);
    // }
    return ::mlir::success();
}
LogicalResult tx8be::ArgMaxOp::inferShapes(DynamicShapeParam &shapeParam) {
    std::vector<int64_t> shape;
    if (shapeParam.inputShapes.empty()) {
        shape = getInput().getType().getShape();
    } else {
        shape = shapeParam.inputShapes[0];
    }

    auto dim     = getDim();
    auto keepDim = getKeepDim();
    llvm::SmallVector<int64_t> newShape;
    for (int i = 0; i < shape.size(); i ++) {
        if (i == dim) {
            if (keepDim) {
                newShape.push_back(1);
            }
        } else {
            newShape.push_back(shape[i]);
        }
    }
    if (newShape.empty()) {
        setKeepDimAttr(mlir::BoolAttr::get(getContext(), true));
        newShape.push_back(1);
    }

    if (shapeParam.inputShapes.empty()) {
        OpBuilder builder(getOperation());
        auto outDataType = getOutput().getType().getElementType();
        auto oType = ::mlir::RankedTensorType::get(newShape, outDataType);
        getOutput().setType(oType);
    } else {
        shapeParam.outputShapes = {{newShape.begin(), newShape.end()}};
    }

    return ::mlir::success();
}
