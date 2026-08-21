//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beOps.h"

using namespace tx8be_mlir;
using namespace mlir;

::mlir::LogicalResult tx8be::ReduceOp::inferLayout() {
    // auto in_op    = getValidDefiningOp(getInput());
    // auto cur_op   = getValidDefiningOp(getOutput());
    // assert(in_op->hasAttr("layout_str"));
    // assert(cur_op->hasAttr("layout_str"));
    // auto i_layout = mlir::cast<StringAttr>(in_op->getAttr("layout_str")).getValue().str();
    // auto o_layout = mlir::cast<StringAttr>(cur_op->getAttr("layout_str")).getValue().str();

    // auto dimensions = getDimensions();
    // auto ctx        = cur_op->getContext();
    // if (isCNNLayout(i_layout) && isCNNLayout(o_layout) &&  (i_layout != o_layout)) {
    //     llvm::SmallVector<int64_t, 6> new_dims;
    //     for (int i = 0; i < dimensions.size(); i++) {
    //         int64_t dim = mlir::cast<IntegerAttr>(dimensions.getValue()[i]).getInt();
    //         new_dims.push_back(i_layout.find(o_layout.at(dim)));
    //     }
    //     OpBuilder builder(ctx);
    //     cur_op->setAttr("dimensions", builder.getI64ArrayAttr(new_dims));
    // }
    // cur_op->setAttr("layout_str", in_op->getAttr("layout_str"));

    // // set mem_layout
    // if (in_op->hasAttr("dev_info")) {
    //     auto i_dev_layout = getDevInfoLayoutMode(in_op);
    //     setDevInfoWithLayout(cur_op->getContext(), cur_op, i_dev_layout);
    // }

    return ::mlir::success();
}

::mlir::LogicalResult tx8be::ReduceOp::inferShapes(DynamicShapeParam &shapeParam) {
    auto i_shape    = getInput().getType().getShape();
    if (!shapeParam.inputShapes.empty()) {
        i_shape = shapeParam.inputShapes[0];
    }
    auto data_type  = getInput().getType().getElementType();
    auto dimensions = getDimensions();

    llvm::SmallVector<int64_t, 6> oShape;
    for (auto s : i_shape) {
        oShape.push_back(s);
    }
    for (int i = 0; i < dimensions.size(); i++) {
        int32_t reduce_dim = mlir::cast<IntegerAttr>(dimensions.getValue()[i]).getInt();
        assert(reduce_dim < i_shape.size());
        oShape[reduce_dim] = 1;
    }

    auto oType = ::mlir::RankedTensorType::get(oShape, data_type);
    tx8be::ReduceOp::getOutput().setType(oType);
    shapeParam.outputShapes = {{oShape.begin(), oShape.end()}};
    return ::mlir::success();
}
