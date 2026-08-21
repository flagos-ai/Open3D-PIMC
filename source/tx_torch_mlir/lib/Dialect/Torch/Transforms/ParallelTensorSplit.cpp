
//===----------------------------------------------------------------------===//
//
//
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <queue>
#include <vector>

#include "PassDetail.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "mlir-c/Support.h"
#include "mlir/CAPI/Support.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;

namespace {

//===----------------------------------------------------------------------===//
// OperationSequence
//===----------------------------------------------------------------------===//
struct OperationSequence {
  SmallVector<Operation *, 3> operations;
  ArrayRef<int64_t> tensor_shape;
  Type tensor_type;
  int64_t tensor_size;
  llvm::ArrayRef<char> tensor_data;
  int64_t split_slice;
  int64_t split_axis;
  int64_t dtype_size;

  SmallVector<Value, 16> externalOutputs;

  OperationSequence(ArrayRef<Operation *> ops) : operations(ops.begin(), ops.end()) {
    // extractTypes();
  }

  OperationSequence() {
    operations.clear();
    externalOutputs.clear();
  }

  void parse(ModuleOp &module);
  int64_t num_elements();
  int64_t getTypeSize(Type tensor_type);
  int64_t calculate_stride_bytes(int64_t axis);
  std::vector<std::vector<char>> split_tensor();
  SmallVector<int64_t, 3> split_shape();
  int64_t split_num();
};

int64_t OperationSequence::getTypeSize(Type tensor_type) {
  if (tensor_type.isF16())
    return 2;
  else if (tensor_type.isBF16())
    return 2;
  else if (tensor_type.isF32())
    return 4;
  else if (tensor_type.isF64())
    return 8;
  else if (tensor_type.isSignedInteger(8))
    return 1;
  else if (tensor_type.isUnsignedInteger(8))
    return 1;
  else if (llvm::isa<mlir::Float8E4M3FNType>(tensor_type))
    return 1;
  else if (llvm::isa<mlir::Float8E8M0FNUType>(tensor_type))
    return 1;
  else if (tensor_type.isSignedInteger(32))
    return 4;
  return 0;
}

SmallVector<int64_t, 3> OperationSequence::split_shape() {
  SmallVector<int64_t, 3> split_tensor_shape;
  for (size_t i = 0; i < tensor_shape.size(); ++i) {
    if (i != split_axis) {
      split_tensor_shape.push_back(tensor_shape[i]);
    } else {
      split_tensor_shape.push_back(split_slice);
    }
  }

  return split_tensor_shape;
}

int64_t OperationSequence::num_elements() {
  int64_t total_num = 1;
  for (auto dim : tensor_shape)
    total_num *= dim;
  return total_num;
}

int64_t OperationSequence::calculate_stride_bytes(int64_t axis) {
  assert((axis >= 0 && axis < tensor_shape.size()) && "Axis out of range.");

  int64_t stride = dtype_size;
  for (size_t i = axis + 1; i < tensor_shape.size(); ++i) {
    stride *= tensor_shape[i];
  }
  return stride;
}

void OperationSequence::parse(ModuleOp &module) {

  externalOutputs.clear();

  assert(operations.size() == 3 && "number of ops does not match.");

  if (auto elementsAttr = operations[0]->getAttrOfType<mlir::ElementsAttr>("value")) {
    tensor_type = elementsAttr.getElementType();
    tensor_shape = elementsAttr.getShapedType().getShape();

    // llvm::outs() << "Tensor shape: [";
    // llvm::interleaveComma(tensor_shape, llvm::outs());
    // llvm::outs() << "]\n";
    // tensor_type.print(llvm::outs());
    dtype_size = getTypeSize(tensor_type);
    tensor_size = num_elements();

    if (auto denseAttr = llvm::dyn_cast<mlir::DenseResourceElementsAttr>(elementsAttr)) {
      tensor_data = denseAttr.getData();
      assert(tensor_data.size() == (size_t)(tensor_size * dtype_size) &&
             "original tensor data size and tensor shape do not match. ");
    }
  }

  mlir::Operation *defining_op = operations[1]->getOperand(1).getDefiningOp();
  if (auto constant_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(*defining_op)) {
    mlir::Attribute valueAttr = constant_op.getValueAttr();
    if (auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(valueAttr)) {
      split_slice = intAttr.getValue().getSExtValue();
      // llvm::outs() << split_slice << "\n";
    }
  }

  defining_op = operations[1]->getOperand(2).getDefiningOp();
  if (auto constant_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(*defining_op)) {
    mlir::Attribute valueAttr = constant_op.getValueAttr();
    if (auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(valueAttr)) {
      split_axis = intAttr.getValue().getSExtValue();
      // llvm::outs() << split_axis << "\n";
    }
  }

  for (Value result : operations[2]->getResults()) {
    externalOutputs.push_back(result);
  }
  // llvm::outs() << "output size:" << externalOutputs.size() << "\n";
}

int64_t OperationSequence::split_num() {
  assert((split_axis >= 0 && split_axis < tensor_shape.size()) && "axis out of range.");
  assert(split_slice > 0 && "slice size must be positive.");
  assert(split_slice < tensor_shape[split_axis] && "slice size larger than axis dimension");

  return tensor_shape[split_axis] / split_slice;
}

std::vector<std::vector<char>> OperationSequence::split_tensor() {
  assert((split_axis >= 0 && split_axis < tensor_shape.size()) && "axis out of range.");
  assert(split_slice > 0 && "slice size must be positive.");
  assert(split_slice < tensor_shape[split_axis] && "slice size larger than axis dimension");

  int64_t slice_num = tensor_shape[split_axis] / split_slice;
  // llvm::outs() << "slice num:" << slice_num << "\n";

  int64_t stride_bytes = calculate_stride_bytes(split_axis) * split_slice;
  // llvm::outs() << "stride bytes:" << stride_bytes << "\n";

  std::vector<std::vector<char>> slices;
  slices.reserve(slice_num);
  for (size_t k = 0; k < slice_num; ++k) {
    slices.emplace_back(tensor_size * dtype_size / slice_num);
  }

  // llvm::outs() << "split tensor num:" << slices.size() << "\n";
  // llvm::outs() << "split tensor size:" << slices[0].size() << "\n";

  if (split_axis == 0) {
    for (size_t i = 0, dst_base = 0; i < slice_num; ++i) {

      const char *src = tensor_data.data() + stride_bytes * i;
      char *dst = slices[i].data() + dst_base;
      dst_base += split_slice * dtype_size;
      std::memcpy(dst, src, split_slice * dtype_size);
    }
  } else {
    size_t axis = 0;
    for (size_t j = 0, dst_base = 0; j < tensor_shape[axis]; ++j) {
      for (size_t i = 0; i < slice_num; ++i) {
        const char *src = tensor_data.data() + stride_bytes * i + calculate_stride_bytes(axis) * j;
        char *dst = slices[i].data() + dst_base;
        std::memcpy(dst, src, split_slice * dtype_size);
      }
      dst_base += split_slice * dtype_size;
    }
  }

  // llvm::outs() << "split tensor num:" << slices.size() << "\n";
  // llvm::outs() << "split tensor size:" << slices[0].size() << "\n";

  return slices;
}

class ParallelTensorSplitPass : public ParallelTensorSplitBase<ParallelTensorSplitPass> {
private:
  void collectSequencesInFunction(ModuleOp &module, mlir::func::FuncOp &func,
                                  SmallVector<OperationSequence, 32> &sequenceVec) {
    func.walk([&](Operation *op) {
      if (llvm::isa<torch::Torch::ValueTensorLiteralOp>(op)) {

        SetVector<Value> tensorOpValues;
        SetVector<Operation *> userOperations;
        SetVector<Operation *> userChildOperations;

        for (Value result : op->getResults()) {
          tensorOpValues.insert(result);
        }

        if (tensorOpValues.size() == 1) {
          for (Operation *user : tensorOpValues[0].getUsers()) {
            userOperations.insert(user);
          }

          if (userOperations.size() == 1) {
            if (llvm::isa<torch::Torch::TorchCustomSplitOp>(userOperations[0])) {
              SetVector<Value> splitOpValues;
              for (Value result : userOperations[0]->getResults()) {
                splitOpValues.insert(result);
              }

              if (splitOpValues.size() == 1) {
                for (Operation *user : splitOpValues[0].getUsers()) {
                  userChildOperations.insert(user);
                }
                if (userChildOperations.size() == 1) {
                  if (llvm::isa<torch::Torch::PrimListUnpackOp>(userChildOperations[0])) {
                    // llvm::outs() << "find split tensor" << "\n";
                    sequenceVec.push_back(OperationSequence());
                    sequenceVec.back().operations.push_back(op);
                    sequenceVec.back().operations.push_back(userOperations[0]);
                    sequenceVec.back().operations.push_back(userChildOperations[0]);

                    sequenceVec.back().parse(module);
                    // sequenceVec.back().split_tensor();
                  }
                }
              }
            }
          }
        }
      }
    });
  }

public:
  ParallelTensorSplitPass() = default;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<OperationSequence, 32> sequenceVec;
    size_t func_count = 0;
    mlir::func::FuncOp mainFunc;
    for (auto func : module.getOps<mlir::func::FuncOp>()) {
      if (func.isExternal())
        continue;
      if (func.getName() == "main") {
        mainFunc = func;
        func_count++;
        collectSequencesInFunction(module, func, sequenceVec);
      }
    }
    assert(func_count == 1);

    for (auto &sequence : sequenceVec) {

      mlir::OpBuilder builder(sequence.operations[0]->getContext());
      Location loc = sequence.operations[0]->getLoc();
      builder.setInsertionPointAfter(sequence.operations[0]);

      Value valueTensor = sequence.operations[0]->getResult(0);
      Value cst = builder.create<Torch::ConstantIntOp>(loc, sequence.split_num());
      auto sliceType = ValueTensorType::get(builder.getContext(), sequence.split_shape(), sequence.tensor_type);

      for (size_t slice_num = 0; slice_num < sequence.externalOutputs.size(); ++slice_num) {

        Value sliceTensor =
            builder.create<torch::Torch::TorchCustomDistributedSliceOp>(loc, sliceType, valueTensor, cst);
        // llvm::outs() << "replace uses" << "\n";
        sequence.externalOutputs[slice_num].replaceAllUsesWith(sliceTensor);
      }

      for (Operation *op : llvm::reverse(sequence.operations)) {
        if (!llvm::isa<torch::Torch::ValueTensorLiteralOp>(op)) {
          op->erase();
        }
      }
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> mlir::torch::Torch::createParallelTensorSplitPass() {
  return std::make_unique<ParallelTensorSplitPass>();
}
