
//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#include "mlir/IR/PatternMatch.h"
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beOps.h"

#include <numeric>
#include <memory>
#include <algorithm>
#include <vector>

using namespace mlir;
using namespace tx8be_mlir;


::mlir::LogicalResult tx8be::AllGatherOp::inferLayout() {
    // auto in_op  = getValidDefiningOp(getInput());
    // auto cur_op = getValidDefiningOp(getOutput());
    // assert(in_op->hasAttr("layout_str"));
    // cur_op->setAttr("layout_str", in_op->getAttr("layout_str"));

    // if (in_op->hasAttr("dev_info")) {
    //     auto i_dev_layout = mlir::cast<tx8be::DevAttr>(in_op->getAttr("dev_info")).getMemLayout().getValue();
    //     setDevInfoWithLayout(cur_op->getContext(), cur_op, i_dev_layout);
    // }
    return ::mlir::success();
}

::mlir::LogicalResult tx8be::AllGatherOp::inferShapes(DynamicShapeParam &shapeParam) {
    auto input_shape = shapeParam.inputShapes.empty() ? getInput().getType().getShape().vec() : shapeParam.inputShapes[0];
    getOutput().setType(getInput().getType());
    int32_t gather_dim = static_cast<int32_t>(getAllGatherDim());
    assert(input_shape.size() > gather_dim);

    auto multi_dim_comm_region_id = getCommRegionId();
    auto shapeTp = multi_dim_comm_region_id.getType().getShape();
    shapeParam.outputShapes = {{input_shape.begin(), input_shape.end()}};
    auto& output_shape = shapeParam.outputShapes[0];
    output_shape[gather_dim] *= shapeTp[1];
    auto oType = ::mlir::RankedTensorType::get(output_shape, getInput().getType().getElementType());
    getOutput().setType(oType);

    return ::mlir::success();
}
