//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#include "mlir/IR/PatternMatch.h"
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beDialect.h"

#include <cstdlib>
#include <cstring>

using namespace mlir;
using namespace tx8be_mlir::tx8be;

namespace {

static bool isBroadcastScalar(Value v) {
  auto shapedTy = dyn_cast<ShapedType>(v.getType());
  if (!shapedTy || !shapedTy.hasRank())
    return false;
  for (int64_t dim : shapedTy.getShape())
    if (dim != 1)
      return false;
  return true;
}

// convert(mul(reshape(x, shape), scalar)) -> reshape(convert(mul(x, scalar)),
// shape) Requires `scalar` to be a broadcast scalar so the mul commutes with
// reshape. Enables CSE of the inner mul+convert with other uses of mul(x,
// scalar).
struct ConvertOfMulOfReshape : public OpRewritePattern<ConvertOp> {
  using OpRewritePattern<ConvertOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ConvertOp convertOp,
                                PatternRewriter &rewriter) const override {
    auto mulOp = convertOp.getOperand().getDefiningOp<MulOp>();
    if (!mulOp)
      return failure();

    ReshapeOp reshapeOp;
    Value other;
    if ((reshapeOp = mulOp.getInput1().getDefiningOp<ReshapeOp>())) {
      other = mulOp.getInput2();
    } else if ((reshapeOp = mulOp.getInput2().getDefiningOp<ReshapeOp>())) {
      other = mulOp.getInput1();
    } else {
      return failure();
    }

    if (!isBroadcastScalar(other))
      return failure();

    auto loc = convertOp.getLoc();
    Value reshapeInput = reshapeOp.getInput();
    auto reshapeInputType = cast<ShapedType>(reshapeInput.getType());

    // newMul produces the same shape as reshapeInput (element-wise scalar mul)
    auto newMulType = reshapeInputType;

    // newConvert: same shape as reshapeInput, element type from original
    // convert result
    auto convertElemType =
        cast<ShapedType>(convertOp.getResult().getType()).getElementType();
    auto newConvertType =
        RankedTensorType::get(reshapeInputType.getShape(), convertElemType);

    // newReshape: restores the original convert's result type (e.g. 3D)
    auto newReshapeType = convertOp.getResult().getType();

    auto newMul = rewriter.create<MulOp>(
        loc, newMulType, reshapeInput, other, mulOp.getLayoutStrAttr(),
        mulOp.getChipParallelAttr(), mulOp.getTileParallelAttr(),
        mulOp.getDevInfoAttr());

    auto newConvert = rewriter.create<ConvertOp>(
        loc, newConvertType, newMul.getResult(), convertOp.getRndModeAttr(),
        convertOp.getLayoutStrAttr(), convertOp.getChipParallelAttr(),
        convertOp.getTileParallelAttr(), convertOp.getDevInfoAttr());

    auto newReshape = rewriter.create<ReshapeOp>(
        loc, newReshapeType, newConvert.getResult(),
        reshapeOp.getTargetShapeAttr(), reshapeOp.getLayoutStrAttr(),
        reshapeOp.getDynAxisAttr(), reshapeOp.getChipParallelAttr(),
        reshapeOp.getTileParallelAttr(), reshapeOp.getDevInfoAttr(),
        reshapeOp.getIShapeIdxAttr(), reshapeOp.getOShapeIdxAttr());

    rewriter.replaceOp(convertOp, newReshape.getResult());
    return success();
  }
};

} // namespace

void ConvertOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  // Controlled by TORCH_MLIR_ENABLE_QUANT_OPTIMIZATION=1.
  const char *enableQuantOpt = getenv("TORCH_MLIR_ENABLE_QUANT_OPTIMIZATION");
  if (enableQuantOpt && strcmp(enableQuantOpt, "1") == 0) {
    results.add<ConvertOfMulOfReshape>(context);
  }
}

void MulOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                        MLIRContext *context) {
  // MulOfReshape intentionally omitted — ConvertOfMulOfReshape on ConvertOp
  // handles the full convert(mul(reshape(x), s)) -> reshape(convert(mul(x, s)))
  // pattern, producing one shared convert for CSE.
}
