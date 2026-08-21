
//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
//===- EliminateReshapeBeforeReduce.cpp - reshape->reduce elimination -----===//
//
// Eliminates a squeeze/unsqueeze reshape that only feeds a reduce-class graph
// output. The handled chain is:
//
//   %r = tx8be.Reshape(%x)            // only inserts / removes size-1 dims
//   %g = tx8be.AllGather(%r) {...}    // optional; rank-preserving, scales one dim
//   %a = <reduce>(%g) {dims, ...}     // ArgMax / Reduce / ReduceOr / All / Any
//   %t = tx8be.Tuple(..., %a, ...)
//   %o = tx8be.Output(%t)
//   func.return %o
//
// The reduce op is rebuilt directly on %x with its reduced dimension(s)
// remapped from the reshape-output coordinates to the reshape-input
// coordinates. The reshape's inserted / removed unit dimensions therefore drop
// out of the reduce result, so the Tuple, Output and function result types are
// updated in place. The reshape itself is deleted when it has no other uses; if
// its result is also consumed elsewhere (e.g. exported as its own graph
// output), the reduce simply bypasses it.
//
// When the reshape result is itself a graph output (a Tuple operand) and the
// reshape's input comes from another op (i.e. the reshape is not the graph's
// first operator), that output slot is also rewritten to return the reshape's
// input directly, dropping the reshape; the slot's shape becomes the
// pre-reshape shape. A reshape fed directly by a graph input is left in place.
//
// Reduce-class ops differ in how they spell their reduced dimensions (ArgMax
// uses a single `dim` integer; the others use a `dimensions` array) and in
// whether they keep the reduced axis as size 1 or drop it. The dims attribute
// is described by an allow-list (the single extension point); the result shape
// is recomputed by each op's own ShapeInferenceOpInterface, so the rewrite
// stays op-agnostic about keep/drop semantics.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Conversion/TorchToTx8be/EliminateReshapeBeforeReduce.h"

#include <optional>

#include "../PassDetail.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beDialect.h"

using namespace mlir;
using namespace mlir::torch;
using namespace tx8be_mlir::tx8be;

namespace {

// Single extension point. Describes where a handled reduce-class op stores its
// reduced dimension(s), or nullopt if `op` is not a handled reduce op. To
// support a new reduce op, add its isa<> case here; the rewrite logic below is
// op-agnostic.
struct ReduceDimsAttr {
  StringRef name; // attribute holding the reduced dim(s)
  bool isArray;   // true: I64ArrayAttr (multi-dim); false: I64Attr (single dim)
};
static std::optional<ReduceDimsAttr> getReduceDimsAttr(Operation *op) {
  if (isa<ArgMaxOp>(op))
    return ReduceDimsAttr{"dim", /*isArray=*/false};
  if (isa<ReduceOp, ReduceOrOp, AllOp, AnyOp>(op))
    return ReduceDimsAttr{"dimensions", /*isArray=*/true};
  return std::nullopt;
}

// A value is a graph input if it is a function block argument or the result of
// a tx8be.Input placeholder wrapping one. A reshape fed by a graph input is
// "the first operator"; a reshape fed by anything else has a real producer op.
static bool isGraphInput(Value v) {
  if (isa<BlockArgument>(v))
    return true;
  if (Operation *def = v.getDefiningOp())
    return isa<InputOp>(def);
  return false;
}

// Aligns a squeeze/unsqueeze reshape: `inShape` and `outShape` must share the
// same non-unit dimensions in the same order, differing only by inserted or
// removed size-1 dimensions. On success, fills `mapOutToIn` so that
// mapOutToIn[j] is the index in `inShape` corresponding to output dim j, or -1
// if output dim j is a size-1 dim with no counterpart in `inShape`. Returns
// false if the shapes are not a clean squeeze/unsqueeze.
static bool alignSqueezeUnsqueeze(ArrayRef<int64_t> inShape, ArrayRef<int64_t> outShape,
                                  SmallVectorImpl<int64_t> &mapOutToIn) {
  mapOutToIn.assign(outShape.size(), -1);
  size_t i = 0, j = 0;
  while (i < inShape.size() && j < outShape.size()) {
    if (inShape[i] == outShape[j]) {
      mapOutToIn[j] = static_cast<int64_t>(i);
      ++i;
      ++j;
    } else if (outShape[j] == 1) {
      ++j; // unit dim inserted by the reshape
    } else if (inShape[i] == 1) {
      ++i; // unit dim removed by the reshape
    } else {
      return false; // real dimension mismatch (split/merge)
    }
  }
  for (; i < inShape.size(); ++i)
    if (inShape[i] != 1)
      return false;
  for (; j < outShape.size(); ++j)
    if (outShape[j] != 1)
      return false;
  return true;
}

// Rewrites a single `<reduce>(tx8be.Reshape(%x))` to `<reduce>(%x)` and returns
// the new result, or nullptr if the pattern does not hold (so the caller leaves
// the tuple operand unchanged). On success the old reduce op is erased; the
// reshape is erased only if it has no remaining uses (when the reshape result
// is also consumed elsewhere — e.g. exported as its own graph output — the
// reduce simply bypasses it and the reshape is kept).
//
// A single tx8be.AllGather may sit between the reshape and the reduce
// (Gemm->Reshape->AllGather->ArgMax->...). AllGather preserves rank and only
// scales its `all_gather_dim` (which stays non-unit), so the reshape's
// squeeze/unsqueeze structure is identical before and after it: the reduce dims
// remap through the same map, and the AllGather is rebuilt on %x with its gather
// dim remapped to the pre-reshape coordinates too. The AllGather result may
// itself also be exported as a graph output (a Tuple operand); that slot is
// rewired onto the rebuilt AllGather and loses the same unit dim.
static Value rewriteReduceOfReshape(Operation *reduceOp, const ReduceDimsAttr &dimsInfo) {
  if (!reduceOp->hasOneUse()) // the sole user must be the output tuple
    return nullptr;

  // Look through an optional intervening AllGather. Besides feeding the reduce,
  // its result may also be a graph output (a Tuple operand); any other consumer
  // would still expect the pre-elimination (unit-dim) shape, so bail then.
  auto allGather = reduceOp->getOperand(0).getDefiningOp<AllGatherOp>();
  if (allGather)
    for (Operation *user : allGather->getUsers())
      if (user != reduceOp && !isa<TupleOp>(user))
        return nullptr;
  Value reshapeVal = allGather ? allGather.getInput() : reduceOp->getOperand(0);
  auto reshape = reshapeVal.getDefiningOp<ReshapeOp>();
  if (!reshape)
    return nullptr;

  auto inTy = dyn_cast<RankedTensorType>(reshape.getInput().getType());
  auto outTy = dyn_cast<RankedTensorType>(reshape.getResult().getType());
  if (!inTy || !outTy || !inTy.hasStaticShape() || !outTy.hasStaticShape())
    return nullptr;

  SmallVector<int64_t> mapOutToIn;
  if (!alignSqueezeUnsqueeze(inTy.getShape(), outTy.getShape(), mapOutToIn))
    return nullptr;

  // Read the reduced dims (reshape-output coords) and remap to input coords.
  int64_t outRank = outTy.getRank();
  SmallVector<int64_t> oldDims, newDims;
  if (dimsInfo.isArray) {
    auto arr = reduceOp->getAttrOfType<ArrayAttr>(dimsInfo.name);
    if (!arr)
      return nullptr;
    for (Attribute a : arr)
      oldDims.push_back(cast<IntegerAttr>(a).getInt());
  } else {
    auto ia = reduceOp->getAttrOfType<IntegerAttr>(dimsInfo.name);
    if (!ia)
      return nullptr;
    oldDims.push_back(ia.getInt());
  }
  for (int64_t d : oldDims) {
    if (d < 0)
      d += outRank;
    if (d < 0 || d >= outRank)
      return nullptr;
    int64_t nd = mapOutToIn[d];
    if (nd < 0) // reduces an inserted unit dim with no counterpart in %x
      return nullptr;
    newDims.push_back(nd);
  }

  // Clone the reduce op onto the reshape input with the remapped dims, then let
  // the op recompute its own result shape via ShapeInferenceOpInterface (called
  // with an empty DynamicShapeParam, which infers from the operand type and
  // sets the result type in place). This keeps each op's keep/drop semantics
  // authoritative instead of replicating them here.
  OpBuilder builder(reduceOp);

  // When an AllGather sits between the reshape and the reduce, rebuild it on %x
  // first, remapping its gather dim from reshape-output to reshape-input coords.
  Value newReduceInput = reshape.getInput();
  if (allGather) {
    int64_t g = allGather.getAllGatherDim();
    if (g < 0 || g >= outRank || mapOutToIn[g] < 0)
      return nullptr; // gathering an inserted unit dim has no counterpart in %x
    Operation *newAg = builder.clone(*allGather.getOperation());
    newAg->setOperand(0, reshape.getInput());
    cast<AllGatherOp>(newAg).setAllGatherDim(mapOutToIn[g]);
    auto agIface = dyn_cast<tx8be_mlir::ShapeInferenceOpInterface>(newAg);
    tx8be_mlir::DynamicShapeParam agShapeParam;
    if (!agIface || failed(agIface.inferShapes(agShapeParam))) {
      newAg->erase();
      return nullptr;
    }
    // Rewire every other consumer (the exported graph output, if any) onto the
    // rebuilt AllGather; that slot's shape becomes the pre-reshape shape and is
    // retyped with the rest of the tuple below.
    allGather.getResult().replaceAllUsesWith(newAg->getResult(0));
    newReduceInput = newAg->getResult(0);
  }

  Operation *newOp = builder.clone(*reduceOp);
  newOp->setOperand(0, newReduceInput);
  if (dimsInfo.isArray)
    newOp->setAttr(dimsInfo.name, builder.getI64ArrayAttr(newDims));
  else
    newOp->setAttr(dimsInfo.name, builder.getI64IntegerAttr(newDims[0]));

  auto shapeIface = dyn_cast<tx8be_mlir::ShapeInferenceOpInterface>(newOp);
  tx8be_mlir::DynamicShapeParam shapeParam;
  if (!shapeIface || failed(shapeIface.inferShapes(shapeParam))) {
    newOp->erase();
    return nullptr;
  }

  Value newResult = newOp->getResult(0);
  reduceOp->getResult(0).replaceAllUsesWith(newResult);
  reduceOp->erase();
  if (allGather && allGather->use_empty())
    allGather.erase();
  if (reshape->use_empty())
    reshape.erase();
  return newResult;
}

class EliminateReshapeBeforeReduce : public EliminateReshapeBeforeReduceBase<EliminateReshapeBeforeReduce> {
public:
  EliminateReshapeBeforeReduce() = default;

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    MLIRContext *context = &getContext();
    Block &block = func.getBody().front();

    auto retOp = dyn_cast<func::ReturnOp>(block.getTerminator());
    if (!retOp || retOp.getNumOperands() != 1)
      return;
    auto outputOp = retOp.getOperand(0).getDefiningOp<OutputOp>();
    if (!outputOp)
      return;
    auto tupleOp = outputOp.getInput().getDefiningOp<TupleOp>();
    if (!tupleOp)
      return;

    // Iterate by index over the live tuple: rewriteReduceOfReshape RAUWs the
    // reduce result (updating the operand in place) and may erase the reshape,
    // but never changes the operand count.
    bool changed = false;
    for (unsigned i = 0, e = tupleOp->getNumOperands(); i < e; ++i) {
      Operation *def = tupleOp->getOperand(i).getDefiningOp();
      if (!def)
        continue;

      // (A) <reduce>(reshape(%x)) -> <reduce>(%x): the reduce bypasses the
      // reshape (which is erased if it has no other uses).
      if (std::optional<ReduceDimsAttr> dimsInfo = getReduceDimsAttr(def)) {
        if (rewriteReduceOfReshape(def, *dimsInfo))
          changed = true;
        continue;
      }

      // (B) A reshape whose result is itself a graph output. When its input
      // comes from another op (the reshape is not the graph's first operator),
      // drop the reshape from the output and return its input directly; the
      // output slot's shape becomes the pre-reshape shape.
      if (auto reshape = dyn_cast<ReshapeOp>(def)) {
        if (!isGraphInput(reshape.getInput())) {
          tupleOp->setOperand(i, reshape.getInput());
          if (reshape->use_empty())
            reshape.erase();
          changed = true;
        }
      }
    }
    if (!changed)
      return;

    // The reduce result types changed; propagate the new types through the
    // tuple, the output and the function result.
    SmallVector<Type> elemTypes(tupleOp.getInputs().getTypes());
    auto tupleType = mlir::TupleType::get(context, elemTypes);
    tupleOp.getResult().setType(tupleType);
    outputOp.getResult().setType(tupleType);
    func.setType(OpBuilder(context).getFunctionType(func.getArgumentTypes(), tupleType));
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> mlir::torch::createEliminateReshapeBeforeReducePass() {
  return std::make_unique<EliminateReshapeBeforeReduce>();
}
