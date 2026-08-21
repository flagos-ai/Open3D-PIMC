
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"

#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"

#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"


using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;

void init() {
    llvm::outs() << "begin init\n";
    // 初始化方言注册器
    mlir::DialectRegistry registry;
    // 加载/注册方言
    registry.insert<mlir::torch::Torch::TorchDialect>();
    // 初始化上下文环境
    mlir::MLIRContext context(registry);
    
    if (context.getOrLoadDialect<mlir::torch::Torch::TorchDialect>()) {
        llvm::outs() << "load TorchDialect success\n";
    }

    mlir::OpBuilder builder(&context);
    auto loc = builder.getUnknownLoc();
    
    // ModuleOp
    auto module = builder.create<mlir::ModuleOp>(loc, "torch");
    builder.setInsertionPointToStart(module.getBody());
    if (!module) {
        llvm::errs() << "Error can't load module torch" << "\n";
        return;
    }

    // ConstOp
    // auto shape = mlir::SmallVector<int64_t>({1});
    auto tensor_type_1 =
      ::mlir::torch::Torch::NnModuleType::get(&context, "torch.int64");

    int64_t value = 1;
    auto const_1 = builder.create<mlir::torch::Torch::ConstantIntOp>(
      loc, tensor_type_1,
      builder.getI64IntegerAttr(value));

    llvm::outs() << "dump module:\n";
    module->print(llvm::outs());
}


int main() { 
    init(); 
}

