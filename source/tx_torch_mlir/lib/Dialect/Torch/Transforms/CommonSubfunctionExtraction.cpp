//===----------------------------------------------------------------------===//
//
//
//
//===----------------------------------------------------------------------===//

#include "PassDetail.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <queue>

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
  SmallVector<Operation *, 16> operations;
  SmallVector<Type, 16> inputTypes;
  SmallVector<Type, 16> outputTypes;
  SmallVector<Value, 16> externalInputs;
  SmallVector<Value, 16> externalOutputs;
  size_t hash;

  OperationSequence(ArrayRef<Operation *> ops)
      : operations(ops.begin(), ops.end()) {
    extractTypes();
    computeSequenceHash();
  }

  void extractTypes();
  void computeSequenceHash();
  // bool operator==(const OperationSequence &other) const;
};

void OperationSequence::extractTypes() {
  inputTypes.clear();
  outputTypes.clear();
  externalInputs.clear();
  externalOutputs.clear();

  SetVector<Value> definedValues;
  SetVector<Value> usedValues;

  for (Operation *op : operations) {
    // 收集所有输出
    for (Value result : op->getResults()) {
      definedValues.insert(result);
    }
    // 收集所有输入
    for (Value operand : op->getOperands()) {
      usedValues.insert(operand);
    }
  }

  // 提取外部输入
  for (Value used : usedValues) {
    if (!definedValues.count(used) &&
        !llvm::is_contained(externalInputs, used)) {
      inputTypes.push_back(used.getType());
      externalInputs.push_back(used);
    }
  }

  // 提取外部输出 （在序列中定义，但未在序列中使用）
  for (Value defined : definedValues) {
    bool isUsedInternally = false;

    for (Operation *user : defined.getUsers()) {
      if (llvm::is_contained(operations, user)) {
        isUsedInternally = true;
        break;
      }
    }

    // 未被内部使用的定义值
    if (!isUsedInternally) {
      outputTypes.push_back(defined.getType());
      externalOutputs.push_back(defined);
    }
  }
}

// bool OperationSequence::operator==(const OperationSequence &other) const {
//   if (operations.size() != other.operations.size() || hash != other.hash)
//     return false;

//   if (inputTypes.size() != other.inputTypes.size()) {
//     return false;
//   }

//   if (outputTypes.size() != other.outputTypes.size()) {
//     return false;
//   }

//   // 检查输入输出类型匹配
//   for (size_t i = 0; i < inputTypes.size(); ++i) {
//     if (inputTypes[i] != other.inputTypes[i]) {
//       return false;
//     }
//   }

//   for (size_t i = 0; i < outputTypes.size(); ++i) {
//     if (outputTypes[i] != other.outputTypes[i]) {
//       return false;
//     }
//   }

//   // 详细检查每个操作
//   for (size_t i = 0; i < operations.size(); ++i) {
//     Operation *op1 = operations[i];
//     Operation *op2 = other.operations[i];

//     // 检查操作类型
//     if (op1->getName() != op2->getName()) {
//       return false;
//     }

//     // 检查操作数数量
//     if (op1->getNumOperands() != op2->getNumOperands()) {
//       return false;
//     }

//     // 检查结果数量
//     if (op1->getNumResults() != op2->getNumResults()) {
//       return false;
//     }

//     // 检查操作数类型（不检查具体值）
//     for (unsigned j = 0; j < op1->getNumOperands(); ++j) {
//       if (op1->getOperand(j).getType() != op2->getOperand(j).getType()) {
//         return false;
//       }
//     }

//     // 检查结果类型
//     for (unsigned j = 0; j < op1->getNumResults(); ++j) {
//       if (op1->getResult(j).getType() != op2->getResult(j).getType()) {
//         return false;
//       }
//     }

//     // 检查属性（简单比较）
//     if (op1->getAttrs().size() != op2->getAttrs().size()) {
//       return false;
//     }

//     for (const NamedAttribute &attr : op1->getAttrs()) {
//       auto otherAttr = op2->getAttr(attr.getName());
//       if (!otherAttr || attr.getValue() != otherAttr) {
//         return false;
//       }
//     }
//   }
//   return true;
// }

void OperationSequence::computeSequenceHash() {
  if (operations.empty()) {
    hash = 0;
  }

  hash = llvm::hash_value(operations.size());
  for (Operation *op : operations) {
    // 哈希操作名称
    hash = llvm::hash_combine(hash, op->getName().getStringRef());

    // 哈希操作数类型
    for (Value operand : op->getOperands()) {
      hash = llvm::hash_combine(hash, operand.getType());
    }

    // 哈希结果类型
    for (Value result : op->getResults()) {
      hash = llvm::hash_combine(hash, result.getType());
    }

    // 哈希属性
    for (const NamedAttribute &attr : op->getAttrs()) {
      hash = llvm::hash_combine(hash, attr.getName().getValue());
      // 可以添加更多属性类型的处理
    }
  }
}

class CommonSubfunctionExtractionPass
    : public CommonSubfunctionExtractionBase<CommonSubfunctionExtractionPass> {
private:
  bool isExtractableOperation(Operation *op) const {
    // Skip terminators, function ops, calls, etc.
    // if (op->hasTrait<OpTrait::IsTerminator>()) return false;
    if (llvm::isa<mlir::func::FuncOp>(op))
      return false;
    if (llvm::isa<mlir::func::CallOp>(op))
      return false;
    if (llvm::isa<mlir::func::ReturnOp>(op))
      return false;

    if (llvm::isa<Torch::ConstantIntOp>(op))
      return false;
    if (llvm::isa<Torch::ConstantFloatOp>(op))
      return false;
    if (llvm::isa<Torch::ValueTensorLiteralOp>(op))
      return false;

    // Skip operations with regions or unknown effects
    if (op->getNumRegions() > 0)
      return false;

    // Skip operations with no results (side-effects only)
    if (op->getNumResults() == 0)
      return false;

    return true;
  }

  bool hasOverlapOperation(const OperationSequence &seq1,
                           const OperationSequence &seq2) {

    llvm::SmallSet<mlir::Operation *, 8> set1;
    for (mlir::Operation *op : seq1.operations) {
      set1.insert(op);
    }

    for (mlir::Operation *op : seq2.operations) {
      if (set1.contains(op)) {
        return true;
      }
    }

    return false;
  }

  void collectSequencesInFunction(
      mlir::func::FuncOp &func,
      DenseMap<size_t, SmallVector<OperationSequence, 8>> &sequenceMap) {

    // llvm::outs() << "collectSequencesInFunction" << "\n";

    // Use a sliding window to find sequences
    SmallVector<Operation *> currentSequence;

    func.walk([&](Operation *op) {
      if (!isExtractableOperation(op)) {
        // llvm::outs() << "skip op:" << op->getName().getStringRef() << "\n";
        currentSequence.clear();
        return;
      }

      currentSequence.push_back(op);

      // Check if we have a valid sequence
      if (currentSequence.size() >= (size_t)minSize &&
          currentSequence.size() <= (size_t)maxSize) {
        // size_t hash = computeSequenceHash(currentSequence);
        OperationSequence sequence(currentSequence);

        // Check if this sequence is valid (has inputs and outputs)
        if (!sequence.inputTypes.empty() && !sequence.outputTypes.empty()) {
          sequenceMap[sequence.hash].push_back(sequence);
          // llvm::outs() << "Found sequence " << sequence.operations.size()
          //              << "\n";
        }
      }

      // Maintain window size
      if (currentSequence.size() >= (size_t)maxSize) {
        currentSequence.erase(currentSequence.begin());
      }

      // extract subsequence with the same end operation
      SmallVector<Operation *> subSequence = currentSequence;
      while (subSequence.size() > (size_t)minSize) {
        subSequence.erase(subSequence.begin());
        OperationSequence sequence(subSequence);

        // Check if this sequence is valid (has inputs and outputs)
        if (!sequence.inputTypes.empty() && !sequence.outputTypes.empty()) {
          sequenceMap[sequence.hash].push_back(sequence);
          // llvm::outs() << "Found sequence " << sequence.operations.size()
          //              << "\n";
        }
      }
    });
  }

  mlir::func::FuncOp createExtractedFunction(ModuleOp &module,
                                             OperationSequence &sequence,
                                             unsigned functionCounter) {

    MLIRContext *context = &getContext();
    mlir::OpBuilder builder(context);

    // 创建函数名
    std::string baseName = "subfunction";
    std::string funcName = baseName + "_" + std::to_string(functionCounter);

    // 创建函数类型
    auto functionType =
        builder.getFunctionType(sequence.inputTypes, sequence.outputTypes);

    // 创建函数
    builder.setInsertionPointToEnd(module.getBody());
    mlir::func::FuncOp newFunc = builder.create<mlir::func::FuncOp>(
        sequence.operations.front()->getLoc(), funcName, functionType);
    newFunc.setPrivate();

    // 创建函数体
    Block *entryBlock = newFunc.addEntryBlock();
    builder.setInsertionPointToStart(entryBlock);

    // 创建映射：外部值 -> 函数参数
    mlir::IRMapping mapping;
    for (unsigned i = 0; i < sequence.externalInputs.size(); ++i) {
      if (i < newFunc.getNumArguments()) {
        mapping.map(sequence.externalInputs[i], newFunc.getArgument(i));
      }
    }

    // 克隆操作到函数中
    SmallVector<Value, 16> functionResults;
    for (Operation *op : sequence.operations) {
      Operation *clonedOp = builder.clone(*op, mapping);

      // 检查哪些结果需要返回
      for (unsigned i = 0; i < op->getNumResults(); ++i) {
        Value originalResult = op->getResult(i);
        Value clonedResult = clonedOp->getResult(i);

        // 如果原始结果被序列外部使用，这个结果需要返回
        bool usedExternally = false;
        for (OpOperand &use : originalResult.getUses()) {
          if (!llvm::is_contained(sequence.operations, use.getOwner())) {
            usedExternally = true;
            break;
          }
        }

        if (usedExternally) {
          functionResults.push_back(clonedResult);
        }
      }
    }

    // 创建返回语句
    builder.create<mlir::func::ReturnOp>(sequence.operations.front()->getLoc(),
                                         functionResults);

    return newFunc;
  }

  void replaceOpSequenceWithSubfunction(func::FuncOp &originalFunc,
                                        OperationSequence &sequence,
                                        func::FuncOp &newFunc) {
    Operation *firstOp = sequence.operations.front();
    mlir::OpBuilder builder(firstOp->getContext());
    Location loc = firstOp->getLoc();

    sequence.extractTypes();
    SmallVector<Value> callArgs(sequence.externalInputs.begin(),
                                sequence.externalInputs.end());

    builder.setInsertionPoint(firstOp);
    auto callOp = builder.create<func::CallOp>(loc, newFunc, callArgs);

    mlir::IRMapping mapping;
    for (auto [idx, output] : llvm::enumerate(sequence.externalOutputs)) {
      mapping.map(output, callOp.getResult(idx));
    }

    for (Value output : sequence.externalOutputs) {
      output.replaceAllUsesWith(mapping.lookup(output));
    }

    for (Operation *op : llvm::reverse(sequence.operations)) {
      op->erase();
    }
  }

public:
  // CommonSubfunctionExtractionPass() = default;
  CommonSubfunctionExtractionPass(int minSize, int minOccurrences, int maxSize,
                                  bool enableRecursive) {
    this->minSize = minSize;
    this->minOccurrences = minOccurrences;
    this->maxSize = maxSize;
    this->enableRecursive = enableRecursive;
  }

  void runOnOperation() override {
    // MLIRContext *context = &getContext();
    ModuleOp module = getOperation();
    llvm::outs() << "Running Common Subfunction Extraction on module" << "\n";

    unsigned functionCounter = 0;
    // Map from hash to sequences
    DenseMap<size_t, SmallVector<OperationSequence, 8>> sequenceMap;

    // Collect sequences from all functions
    size_t func_count = 0;
    mlir::func::FuncOp mainFunc;
    for (auto func : module.getOps<mlir::func::FuncOp>()) {
      if (func.isExternal())
        continue;
      collectSequencesInFunction(func, sequenceMap);
      mainFunc = func;
      func_count++;
    }
    assert(func_count == 1);

    SmallVector<SmallVector<OperationSequence, 8>, 8> repeatsVec;
    // Extract sequences that occur frequently enough
    for (auto &entry : sequenceMap) {
      auto &sequences = entry.second;

      if (sequences.size() >= (size_t)minOccurrences) {
        repeatsVec.push_back(sequences);
      }
      // else {
      //   if (sequences[0].operations.size() == 6) {
      //     llvm::outs() << "no select first operation:" <<
      //     sequences[0].operations[0]->getName().getStringRef()
      //                  << "\n";

      //     for (Value operand : sequences[0].operations[0]->getOperands()) {
      //       llvm::outs() << "no select first operation input type:" <<
      //       operand.getType() << "\n";
      //     }

      //     for (Value result : sequences[0].operations[0]->getResults()) {
      //       llvm::outs() << "no select first operation output type:" <<
      //       result.getType() << "\n";
      //     }
      //   }
      // }
    }

    std::sort(repeatsVec.begin(), repeatsVec.end(),
              [](const SmallVector<OperationSequence, 8> &a,
                 const SmallVector<OperationSequence, 8> &b) {
                if (a.size() > b.size())
                  return true;
                if ((a.size() == b.size()) &&
                    (a[0].operations.size() >= b[0].operations.size()))
                  return true;
                return false;
              });

    // filter
    SmallVector<SmallVector<OperationSequence, 8>, 8> selectedVec;

    for (const auto &seqs : repeatsVec) {
      bool isOverlap = false;
      for (const auto &selected : selectedVec) {
        if (hasOverlapOperation(selected[0], seqs[0])) {
          isOverlap = true;
          break;
        }
      }
      if (!isOverlap) {
        selectedVec.push_back(seqs);
      }
    }

    // llvm::outs() << "selectedVec size:" << selectedVec.size() << "\n";

    for (auto &repeats : selectedVec) {
      // llvm::outs() << "repeats size:" << repeats.size()
      //              << "\n";
      // llvm::outs() << "operation size:" << repeats[0].operations.size()
      //              << "\n";
      // llvm::outs() << "first operation:" <<
      // repeats[0].operations[0]->getName().getStringRef()
      //              << "\n";
      functionCounter += 1;
      mlir::func::FuncOp newFunc =
          createExtractedFunction(module, repeats[0], functionCounter);

      for (auto &seq : repeats) {
        replaceOpSequenceWithSubfunction(mainFunc, seq, newFunc);
        // module.print(llvm::outs() << "----------template-----------");
      }
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::torch::Torch::createCommonSubfunctionExtractionPass(
    int minSize, int minOccurrences, int maxSize, bool enableRecursive) {
  return std::make_unique<CommonSubfunctionExtractionPass>(
      minSize, minOccurrences, maxSize, enableRecursive);
}
