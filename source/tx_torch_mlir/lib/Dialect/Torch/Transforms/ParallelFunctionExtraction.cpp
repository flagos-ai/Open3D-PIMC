
//===----------------------------------------------------------------------===//
//
//
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <queue>

#include "PassDetail.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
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
  SmallVector<Operation *, 32> operations;
  SmallVector<Type, 16> inputTypes;
  SmallVector<Type, 16> outputTypes;
  SmallVector<Value, 16> externalInputs;
  SmallVector<Value, 16> externalOutputs;
  size_t hash;

  OperationSequence(ArrayRef<Operation *> ops) : operations(ops.begin(), ops.end()) {
    // extractTypes();
    // computeSequenceHash();
  }

  OperationSequence() {
    operations.clear();
    inputTypes.clear();
    outputTypes.clear();
    externalInputs.clear();
    externalOutputs.clear();
  }

  void extractTypes();
  void computeSequenceHash();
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
    if (!definedValues.count(used) && !llvm::is_contained(externalInputs, used)) {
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

class ParallelFunctionExtractionPass : public ParallelFunctionExtractionBase<ParallelFunctionExtractionPass> {
private:
  bool isCommunicationOperation(Operation *op) const {
    if (llvm::isa<torch::Torch::TorchCustomReduceSumOp>(op))
      return true;

    if (llvm::isa<torch::Torch::TorchCustomAllGatherOp>(op))
      return true;

    if (llvm::isa<torch::Torch::TorchCustomReduceScatterOp>(op))
      return true;

    return false;
  }

  bool areEqualOperations(Operation *op1, Operation *op2) {
    //
    if (op1 == op2) {
      return false;
    }

    // 检查操作类型
    if (op1->getName() != op2->getName()) {
      return false;
    }

    // 检查操作数数量
    if (op1->getNumOperands() != op2->getNumOperands()) {
      return false;
    }

    // 检查结果数量
    if (op1->getNumResults() != op2->getNumResults()) {
      return false;
    }

    // 检查操作数类型（不检查具体值）
    for (unsigned j = 0; j < op1->getNumOperands(); ++j) {
      if (op1->getOperand(j).getType() != op2->getOperand(j).getType()) {
        return false;
      }
    }

    // 检查结果类型
    for (unsigned j = 0; j < op1->getNumResults(); ++j) {
      if (op1->getResult(j).getType() != op2->getResult(j).getType()) {
        return false;
      }
    }

    // 检查属性（简单比较）
    if (op1->getAttrs().size() != op2->getAttrs().size()) {
      return false;
    }

    for (const NamedAttribute &attr : op1->getAttrs()) {
      auto otherAttr = op2->getAttr(attr.getName());
      if (!otherAttr || attr.getValue() != otherAttr) {
        return false;
      }
    }

    return true;
  }

  // owned：已被某条 sequence 占有的 op 集合，跨整个函数的所有通信 op 共享。
  // 多个通信 op（如注意力的 all_gather 与 MoE 的 reduce）向上递归时会覆盖
  // 同一段公共上游（embedding→rms_norm→linear 链）。一个 op 只允许属于一条
  // sequence，递归碰到已被占有的 op 就停止、不收集，从根本上避免不同
  // sequence 持有同一 op 指针（删除时会产生悬空指针）。
  void checkParallelNode(SmallVector<Operation *, 8> &ops, SmallVector<OperationSequence, 8> &parallel_sequences,
                         size_t tensor_size, llvm::SmallPtrSetImpl<Operation *> &owned) {
    if (ops.size() == tensor_size) {
      for (size_t i = 0; i < tensor_size - 1; ++i) {
        if (!areEqualOperations(ops[i], ops[i + 1])) {
          return;
        }
      }

      // 任一 op 已被别的 sequence 占有则本层不收集，也不再向上递归
      for (size_t i = 0; i < tensor_size; ++i) {
        if (ops[i] == nullptr || owned.count(ops[i])) {
          return;
        }
      }

      for (size_t i = 0; i < tensor_size; ++i) {
        parallel_sequences[i].operations.push_back(ops[i]);
        owned.insert(ops[i]);
      }

      for (size_t i = 0; i < ops[0]->getOperands().size(); ++i) {
        SmallVector<Operation *, 8> pre_ops;
        for (size_t j = 0; j < tensor_size; ++j) {
          pre_ops.push_back(ops[j]->getOperands()[i].getDefiningOp());
        }
        checkParallelNode(pre_ops, parallel_sequences, tensor_size, owned);
      }

    } else {
      return;
    }
  }

  void collectSequencesInFunction(mlir::func::FuncOp &func,
                                  std::vector<SmallVector<OperationSequence, 8>> &sequencesVec, uint64_t tensor_size) {
    // 跨本函数所有通信 op 共享的 ownership 表
    llvm::SmallPtrSet<Operation *, 32> owned;
    func.walk([&](Operation *op) {
      if (isCommunicationOperation(op)) {
        // llvm::outs() << "find reduce sum" << "\n";
        mlir::Operation *list_construct_op = op->getOperands()[0].getDefiningOp();
        // auto constant_op = mlir::dyn_cast<torch::Torch::ConstantIntOp>(
        //     op->getOperands()[1].getDefiningOp());
        // uint64_t tensor_size;
        // if (constant_op) {
        //   tensor_size = constant_op.getValue();
        //   // llvm::outs() << "reduce sum tensor size:" << tensor_size <<
        //   "\n";
        // }

        if (llvm::isa<torch::Torch::PrimListConstructOp>(list_construct_op)) {
          mlir::ValueRange inputs = list_construct_op->getOperands();
          assert(inputs.size() == tensor_size && "mismatch between inputs and parameters of communication "
                                                 "operator.");
          // llvm::outs() << "input tensor size:" << inputs.size() << "\n";
          SmallVector<Operation *, 8> pre_ops;
          SmallVector<OperationSequence, 8> parallel_sequences;
          for (auto input : inputs) {
            pre_ops.push_back(input.getDefiningOp());
            parallel_sequences.push_back(OperationSequence());
          }
          checkParallelNode(pre_ops, parallel_sequences, tensor_size, owned);

          for (auto sequence : parallel_sequences) {
            if (sequence.operations.size() > 0) {
              sequence.computeSequenceHash();
              sequence.extractTypes();
              // sequenceMap[sequence.hash].push_back(sequence);
            }
          }
          sequencesVec.push_back(parallel_sequences);
        }
      }
    });
  }

  mlir::func::FuncOp createExtractedFunction(ModuleOp &module, OperationSequence &sequence, unsigned functionCounter) {

    MLIRContext *context = &getContext();
    mlir::OpBuilder builder(context);

    // 创建函数名
    std::string baseName = "parallel_function";
    std::string funcName = baseName + "_" + std::to_string(functionCounter);

    // 创建函数类型
    auto functionType = builder.getFunctionType(sequence.inputTypes, sequence.outputTypes);

    // 创建函数
    builder.setInsertionPointToEnd(module.getBody());
    mlir::func::FuncOp newFunc =
        builder.create<mlir::func::FuncOp>(sequence.operations.back()->getLoc(), funcName, functionType);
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
    // sequence中op由尾部查询获取，所以需要逆序
    for (Operation *op : llvm::reverse(sequence.operations)) {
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
    builder.create<mlir::func::ReturnOp>(sequence.operations.back()->getLoc(), functionResults);

    return newFunc;
  }

  void replaceOpSequenceWithSubfunction(func::FuncOp &originalFunc, OperationSequence &sequence,
                                        func::FuncOp &newFunc) {
    // Operation *firstOp = sequence.operations.back();
    Operation *firstOp = sequence.operations.front();
    mlir::OpBuilder builder(firstOp->getContext());
    Location loc = firstOp->getLoc();

    sequence.extractTypes();
    SmallVector<Value> callArgs(sequence.externalInputs.begin(), sequence.externalInputs.end());

    builder.setInsertionPoint(firstOp);
    auto callOp = builder.create<func::CallOp>(loc, newFunc, callArgs);

    mlir::IRMapping mapping;
    for (auto [idx, output] : llvm::enumerate(sequence.externalOutputs)) {
      mapping.map(output, callOp.getResult(idx));
    }

    for (Value output : sequence.externalOutputs) {
      output.replaceAllUsesWith(mapping.lookup(output));
    }

    for (Operation *op : sequence.operations) {
      op->erase();
    }
  }

  void splitParallelFunction(func::FuncOp &func, int rank) {
    func.walk([&](Operation *op) {
      if (isCommunicationOperation(op)) {

        mlir::Operation *list_construct_op = op->getOperands()[0].getDefiningOp();

        Value input = list_construct_op->getOperand(rank);
        mlir::ValueRange operands_range(input);

        if (llvm::isa<torch::Torch::PrimListConstructOp>(list_construct_op)) {
          mlir::OpBuilder builder(list_construct_op);
          builder.setInsertionPoint(list_construct_op);
          auto newOp = builder.create<torch::Torch::PrimListConstructOp>(
              list_construct_op->getLoc(), list_construct_op->getResultTypes(), operands_range);

          list_construct_op->replaceAllUsesWith(newOp);
          list_construct_op->erase();
        }
      }
    });
  }

  void eraseBind2SyncFunction(func::FuncOp &func) {
    func.walk([&](Operation *op) {
      if (llvm::isa<torch::Torch::TorchCustomBind2SyncOp>(op)) {

        mlir::Operation *list_construct_op = op->getOperands()[0].getDefiningOp();

        mlir::Operation *real_input = list_construct_op->getOperand(0).getDefiningOp();
        // mlir::ValueRange operands_range(real_input);

        op->replaceAllUsesWith(real_input);
        op->erase();
        list_construct_op->erase();
      }
    });
  }

  // reduce_scatter 输出 [tp, ...shard]，fx 导出的 reduced[i] 会展开成
  // aten.slice.Tensor(dim=0, i, i+1, 1) + aten.squeeze.dim(0)。只在
  // reduce_scatter 的 user 链恰好是 单个 slice→squeeze 时执行变换；一旦
  // 出现多条下标链（reduce_scatter 被多个 slice 使用），保持原样不动。
  void eraseReduceScatterSliceSqueeze(func::FuncOp &func) {
    SmallVector<Operation *> sliceOpsToErase;
    SmallVector<Operation *> squeezeOpsToErase;

    func.walk([&](torch::Torch::TorchCustomReduceScatterOp rsOp) {
      if (!rsOp->hasOneUse())
        return;

      Operation *sliceOp = *rsOp->user_begin();
      if (!llvm::isa<torch::Torch::AtenSliceTensorOp>(sliceOp))
        return;
      if (!sliceOp->hasOneUse())
        return;

      Operation *squeezeOp = *sliceOp->user_begin();
      if (!llvm::isa<torch::Torch::AtenSqueezeDimOp>(squeezeOp))
        return;

      // reduce_scatter 的结果 shape 改成 squeeze 的输出 shape
      rsOp->getResult(0).setType(squeezeOp->getResult(0).getType());
      // 下游全部改吃 reduce_scatter 的结果
      squeezeOp->getResult(0).replaceAllUsesWith(rsOp->getResult(0));
      squeezeOpsToErase.push_back(squeezeOp);
      sliceOpsToErase.push_back(sliceOp);
    });

    for (Operation *op : squeezeOpsToErase)
      op->erase();
    for (Operation *op : sliceOpsToErase)
      op->erase();
  }

public:
  ParallelFunctionExtractionPass(int tpSize) { this->tpSize = tpSize; }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // Map from hash to sequences
    // DenseMap<size_t, SmallVector<OperationSequence, 8>> sequenceMap;
    std::vector<SmallVector<OperationSequence, 8>> sequencesVec;

    // Collect sequences from all functions
    size_t func_count = 0;
    mlir::func::FuncOp mainFunc;
    for (auto func : module.getOps<mlir::func::FuncOp>()) {
      if (func.isExternal())
        continue;
      collectSequencesInFunction(func, sequencesVec, tpSize);
      mainFunc = func;
      func_count++;
    }

    assert(func_count == 1);
    splitParallelFunction(mainFunc, 0);

    if (auto retOp = dyn_cast<mlir::func::ReturnOp>(mainFunc.getBody().front().getTerminator())) {
      SmallVector<Operation *, 16> ret_ops;
      for (Value v : retOp.getOperands()) {
        if (Operation *defOp = v.getDefiningOp()) {
          ret_ops.push_back(defOp);
        }
      }

      for (auto sequences : sequencesVec) {
        for (size_t i = 1; i < sequences.size(); ++i) {
          for (auto op : sequences[i].operations) {
            auto it = std::find(ret_ops.begin(), ret_ops.end(), op);
            if (it != ret_ops.end()) {
              ret_ops.erase(it);
            }
          }
        }
      }

      SmallVector<Value, 16> functionResults;
      SmallVector<Type, 16> newResults;

      auto old_operands = retOp.getOperands();
      for (auto op : ret_ops) {
        for (unsigned i = 0; i < op->getNumResults(); ++i) {
          if (llvm::is_contained(old_operands, op->getResult(i))) {
            functionResults.push_back(op->getResult(i));
            newResults.push_back(op->getResult(i).getType());
          }
        }
      }

      for (auto sequences : sequencesVec) {
        for (size_t i = 1; i < sequences.size(); ++i) {

          llvm::SmallPtrSet<Operation *, 32> seen;
          SmallVector<Operation *, 32> uniqueOps;
          for (Operation *op : sequences[i].operations) {
            if (seen.count(op) == 0) {
              seen.insert(op);
              uniqueOps.push_back(op);
            }
          }

          llvm::sort(uniqueOps, [](Operation *a, Operation *b) {
            assert(a->getBlock() == b->getBlock() && "ops in different blocks");
            return !a->isBeforeInBlock(b);
          });

          for (auto op : uniqueOps) {
            op->dropAllUses();
            op->erase();
          }
        }
      }

      auto oldType = mainFunc.getFunctionType();
      ArrayRef<Type> old_inputs = oldType.getInputs();
      Block &entry = mainFunc.getBody().front();

      llvm::BitVector used(old_inputs.size(), false);
      for (BlockArgument arg : entry.getArguments())
        if (!arg.use_empty())
          used.set(arg.getArgNumber());

      // for (unsigned i = 0, e = used.size(); i != e; ++i)
      //   llvm::outs() << (used.test(i) ? '1' : '0');
      // llvm::outs() << '\n';

      SmallVector<Type> new_inputs;
      for (auto [idx, ty] : llvm::enumerate(old_inputs))
        if (used.test(idx))
          new_inputs.push_back(ty);

      mlir::OpBuilder builder(retOp);
      builder.create<mlir::func::ReturnOp>(retOp->getLoc(), functionResults);
      retOp.erase();

      auto newType = mlir::FunctionType::get(builder.getContext(), new_inputs, newResults);
      mainFunc.setType(newType);

      for (unsigned i = used.size(); i-- > 0;)
        if (!used.test(i))
          entry.eraseArgument(i);

      eraseBind2SyncFunction(mainFunc);
      eraseReduceScatterSliceSqueeze(mainFunc);
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> mlir::torch::Torch::createParallelFunctionExtractionPass(int tpSize) {
  return std::make_unique<ParallelFunctionExtractionPass>(tpSize);
}
