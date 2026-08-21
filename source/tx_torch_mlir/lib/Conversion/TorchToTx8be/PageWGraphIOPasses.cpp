//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
//===- PageWGraphIOPasses.cpp - PageW graph input/output passes -----------===//
//
// Passes that adjust how tx8be ops connect to a function's graph inputs and
// outputs. Currently both passes only handle tx8be::PageWOp, but each exposes a
// single extension point so more op types can be supported later:
//
//   * RedirectPageWInput  - redirect a handled op's chained input operand back
//                           to the original graph input (see
//                           getRedirectInputOperandIdx).
//   * ExposePageWOutput   - append a handled op's results to the graph output
//                           tuple (see isExposedOutputOp).
//
// These were split out of TorchToTx8be.cpp for readability; they depend only on
// the tx8be dialect and the generated pass base classes.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Conversion/TorchToTx8be/PageWGraphIOPasses.h"

#include "../PassDetail.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beDialect.h"
#include <optional>

using namespace mlir;
using namespace mlir::torch;

namespace {

// Single extension point for RedirectPageWInput.
//
// Returns the index of the operand that carries the "chained input" for a
// handled op type, or std::nullopt if `op` is not handled. The chained input
// is the operand whose producer chain is climbed and which gets rewritten to
// the graph input (typically the operand whose value flows through the op's
// result, e.g. an in-place updated cache).
//
// To support a new op type later, add a case here returning the index of its
// input operand. The walk and climbing logic below are type-agnostic and need
// no change.
static std::optional<unsigned> getRedirectInputOperandIdx(Operation *op) {
  if (isa<tx8be_mlir::tx8be::PageWOp>(op))
    return 0; // tx8be.PageW $input
  if (isa<tx8be_mlir::tx8be::FusedKvCompressOp>(op))
    return 10; // tx8be.FusedKvCompress $kv_initial_sparse_cache
  return std::nullopt;
}

// Walks ops of the handled types (see getRedirectInputOperandIdx; currently
// only tx8be::PageWOp). For each such op, if its tracked input operand is not a
// graph input, follow the parent op that defines the operand: as long as the
// parent is also a handled type, keep climbing (using that parent's own tracked
// operand), until reaching a graph input, then rewrite the op's input operand
// to that graph input. If a parent is not a handled type before a graph input
// is reached, give up on that operand.
class RedirectPageWInput : public RedirectPageWInputBase<RedirectPageWInput> {
public:
  RedirectPageWInput() = default;

  // A value is a graph input if it is a function block argument, or the result
  // of a tx8be.Input placeholder op wrapping a block argument.
  static bool isGraphInput(Value v) {
    if (isa<BlockArgument>(v))
      return true;
    if (Operation *def = v.getDefiningOp())
      return isa<tx8be_mlir::tx8be::InputOp>(def);
    return false;
  }

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();

    func.walk([&](Operation *op) {
      std::optional<unsigned> inIdx = getRedirectInputOperandIdx(op);
      if (!inIdx)
        return; // Not a handled op type.

      Value cur = op->getOperand(*inIdx);
      if (isGraphInput(cur))
        return;

      // Climb parent ops of a handled type until reaching a graph input.
      while (!isGraphInput(cur)) {
        Operation *def = cur.getDefiningOp();
        std::optional<unsigned> parentIdx =
            def ? getRedirectInputOperandIdx(def) : std::nullopt;
        if (!parentIdx)
          return; // Parent is not a handled type: give up.
        cur = def->getOperand(*parentIdx);
      }

      // `cur` is a graph input: redirect this op's input operand to it.
      op->setOperand(*inIdx, cur);
    });
  }
};

// Single extension point for ExposePageWOutput.
//
// Returns true if the results of `op` should be exposed as graph outputs.
// Currently only tx8be::PageWOp. To support a new op type later, add its
// isa<> here; the logic below is type-agnostic and needs no change.
static bool isExposedOutputOp(Operation *op) {
  return isa<tx8be_mlir::tx8be::PageWOp, tx8be_mlir::tx8be::FusedKvCompressOp>(op);
}

// Makes the results of handled ops (see isExposedOutputOp; currently only
// tx8be::PageWOp) appear as graph outputs. The graph output is expected to flow
// through `func.return %o`, where `%o = tx8be.Output(%t)` and
// `%t = tx8be.Tuple(...)` (the structure produced by InsertTx8bePlaceholder for
// multi-output functions). Any handled-op result not already part of the output
// tuple is appended to it, and the Tuple/Output ops and the function result
// type are updated accordingly. The pass keeps the invariant that the graph
// output is fed by a tx8be.Tuple.
class ExposePageWOutput : public ExposePageWOutputBase<ExposePageWOutput> {
public:
  ExposePageWOutput() = default;

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    Block &block = func.getBody().front();
    MLIRContext *context = &getContext();

    auto retOp = dyn_cast<func::ReturnOp>(block.getTerminator());
    if (!retOp || retOp.getNumOperands() != 1)
      return;

    // The graph output flows through a single tx8be.Output op.
    auto outputOp =
        retOp.getOperand(0).getDefiningOp<tx8be_mlir::tx8be::OutputOp>();
    if (!outputOp)
      return;

    // Current graph output values: either the operands of a feeding Tuple op,
    // or the single value wrapped directly by the Output op.
    auto tupleOp =
        outputOp.getInput().getDefiningOp<tx8be_mlir::tx8be::TupleOp>();
    SmallVector<Value> outVals;
    if (tupleOp)
      outVals.assign(tupleOp.getInputs().begin(), tupleOp.getInputs().end());
    else
      outVals.push_back(outputOp.getInput());

    // Collect handled-op results in deterministic walk order, appending any
    // that are not already part of the graph output.
    llvm::SmallPtrSet<Value, 8> present(outVals.begin(), outVals.end());
    size_t origNum = outVals.size();
    func.walk([&](Operation *op) {
      if (!isExposedOutputOp(op))
        return;
      for (Value res : op->getResults())
        if (present.insert(res).second)
          outVals.push_back(res);
    });
    if (outVals.size() == origNum)
      return; // Every handled-op result is already a graph output.

    // Rebuild Tuple -> Output -> return with the extended output list.
    OpBuilder builder(outputOp);
    SmallVector<Type> elemTypes;
    for (Value v : outVals)
      elemTypes.push_back(v.getType());
    auto tupleType = mlir::TupleType::get(context, elemTypes);

    std::vector<NamedAttribute> tupleAttrs;
    tupleAttrs.push_back(builder.getNamedAttr(
        "input_nums", builder.getI64IntegerAttr(outVals.size())));
    tupleAttrs.push_back(
        builder.getNamedAttr("layout_str", builder.getStringAttr("Tuple")));
    auto newTuple = builder.create<tx8be_mlir::tx8be::TupleOp>(
        outputOp.getLoc(), tupleType, outVals, tupleAttrs);

    std::vector<NamedAttribute> outputAttrs;
    outputAttrs.push_back(
        builder.getNamedAttr("layout_str", builder.getStringAttr("Tuple")));
    auto newOutput = builder.create<tx8be_mlir::tx8be::OutputOp>(
        outputOp.getLoc(), tupleType, ValueRange{newTuple.getOutput()},
        outputAttrs);

    retOp.setOperand(0, newOutput);

    // Update the function result type to the new tuple type.
    func.setType(builder.getFunctionType(func.getArgumentTypes(), tupleType));

    // Clean up the old ops now that they are unused.
    if (outputOp.use_empty())
      outputOp.erase();
    if (tupleOp && tupleOp.use_empty())
      tupleOp.erase();
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
mlir::torch::createRedirectPageWInputPass() {
  return std::make_unique<RedirectPageWInput>();
}

std::unique_ptr<OperationPass<func::FuncOp>>
mlir::torch::createExposePageWOutputPass() {
  return std::make_unique<ExposePageWOutput>();
}
