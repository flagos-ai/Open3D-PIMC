//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beOps.h"

using namespace tx8be_mlir;
using namespace mlir;

::mlir::LogicalResult tx8be::AllOp::inferLayout() {
    // auto in_op    = getValidDefiningOp(getInput());
    // auto cur_op   = getValidDefiningOp(getOutput());
    // assert(in_op->hasAttr("layout_str"));
    // assert(cur_op->hasAttr("layout_str"));
    // auto i_layout = mlir::cast<StringAttr>(in_op->getAttr("layout_str")).getValue().str();
    // auto o_layout = mlir::cast<StringAttr>(cur_op->getAttr("layout_str")).getValue().str();

    // auto dimensions = getDimensions();
    // auto ctx        = cur_op->getContext();
    // OpBuilder builder(ctx);
    // if (isCNNLayout(i_layout) && (i_layout != o_layout)) {
    //     if (i_layout.size() == 4)
    //         cur_op->setAttr("layout_str", builder.getStringAttr("NTensor"));
    //     else
    //         cur_op->setAttr("layout_str", builder.getStringAttr("Tensor"));
    // } else {
    //     cur_op->setAttr("layout_str", in_op->getAttr("layout_str"));
    // }

    // // set mem_layout
    // if (in_op->hasAttr("dev_info")) {
    //     auto i_dev_layout = getDevInfoLayoutMode(in_op);
    //     setDevInfoWithLayout(cur_op->getContext(), cur_op, i_dev_layout);
    // }

    return ::mlir::success();
}

::mlir::LogicalResult tx8be::AllOp::inferShapes(DynamicShapeParam &shapeParam) {
    auto i_shape    = getInput().getType().getShape();
    if (!shapeParam.inputShapes.empty()) {
        i_shape = shapeParam.inputShapes[0];
    }
    auto data_type  = getOutput().getType().getElementType();
    auto dimsAttr = tx8be::AllOp::getDimensions().getValue();
    auto keepDim = getKeepDim();

    llvm::SmallVector<int64_t> oShape;
    if (dimsAttr.size() == 1) {
        if (mlir::cast<IntegerAttr>(dimsAttr[0]).getInt() == -1) {
            oShape.push_back(1);
            auto oType = ::mlir::RankedTensorType::get(oShape, data_type);
            tx8be::AllOp::getOutput().setType(oType);
            shapeParam.outputShapes = {{oShape.begin(), oShape.end()}};
            return ::mlir::success();
        }
    }
    for (int i = 0; i < i_shape.size(); i ++) {
        bool reduce_flag = false;
        for (int di = 0; di < dimsAttr.size(); di++) {
            if (mlir::cast<IntegerAttr>(dimsAttr[di]).getInt() == i)
                reduce_flag = true;
        }
        if (reduce_flag || i_shape[i]== 0) {
            if (keepDim) {
                oShape.push_back(1);
            }
        } else {
            oShape.push_back(i_shape[i]);
        }
    }
    if (oShape.size()==0)
        oShape.push_back(1);
    // for (int i = 0; i < dimensions.size(); i++) {
    //     int32_t reduce_dim = (dimensions.getValue()[i]).cast<IntegerAttr>().getInt();
    //     assert(reduce_dim < i_shape.size());
    //     oShape[reduce_dim] = 1;
    // }

    auto oType = ::mlir::RankedTensorType::get(oShape, data_type);
    tx8be::AllOp::getOutput().setType(oType);
    shapeParam.outputShapes = {{oShape.begin(), oShape.end()}};
    return ::mlir::success();
}
