
#include <vector>
#include <cstdint>
#include <string>

#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beDialect.h"

using namespace mlir;
using namespace tx8be_mlir;
using namespace tx8be_mlir::tx8be;

void init() {
    llvm::outs() << "begin init\n";
    // 初始化方言注册器
    mlir::DialectRegistry registry;
    // 加载/注册方言
    registry.insert<tx8be_mlir::tx8be::Tx8beDialect>();
    // 初始化上下文环境
    mlir::MLIRContext context(registry);

    if (context.getOrLoadDialect<tx8be_mlir::tx8be::Tx8beDialect>()) {
        llvm::outs() << "load Tx8beDialect success\n";
    }

    if (context.getOrLoadDialect<func::FuncDialect>()) {
        llvm::outs() << "load FuncDialect success\n";
    }

    auto layout = tx8be_mlir::tx8be::LayoutMode::Tensor;
    llvm::outs() << "layout: " << stringifyEnum(layout) << "\n";

    // LayoutAttr
    auto tensor_attr = tx8be_mlir::tx8be::LayoutModeAttr::get(&context, layout);
    llvm::outs() << "tensor LayoutModeAttribute :\t";
    llvm::outs() << stringifyEnum(tensor_attr.getValue()) << "\n";

    mlir::OpBuilder builder(&context);
    auto loc = builder.getUnknownLoc();

    // ModuleOp
    auto module = builder.create<mlir::ModuleOp>(loc, "tx8be");
    builder.setInsertionPointToStart(module.getBody());
    if (!module) {
        llvm::errs() << "Error can't load module torch" << "\n";
        return;
    }

    // InputOp
    auto input_type_1 = RankedTensorType::get({8, 40, 128}, builder.getF16Type());
    auto output_type = RankedTensorType::get({8, 40, 128}, builder.getF16Type());
    auto funcType = mlir::FunctionType::get(builder.getContext(), {input_type_1}, {output_type});
    auto funcOp = builder.create<mlir::func::FuncOp>(loc, "main", funcType);

    mlir::Block *entry = funcOp.addEntryBlock();
    auto arg0_val = entry->getArgument(0);
    llvm::outs() << entry->getNumArguments() << "\n";

    builder.setInsertionPointToStart(entry);

    std::vector<NamedAttribute> attrs;
    attrs.push_back(builder.getNamedAttr("layout_str", builder.getStringAttr("NTensor")));

    auto inputOp = builder.create<tx8be::InputOp>(
        loc, input_type_1, ValueRange{arg0_val}, attrs);

    // ConstantOp
    auto constant_type = RankedTensorType::get({128}, builder.getF16Type());
    std::vector<char> constant_128_fp16(128*2, 0);

    AsmResourceBlob::DeleterFn cppDeleter = {};
    AsmResourceBlob blob(
        llvm::ArrayRef(
            static_cast<const char *>(constant_128_fp16.data()),
            constant_128_fp16.size() * sizeof(char)), 
        sizeof(uint16_t), std::move(cppDeleter), false);

    std::string dense_name = "constant_128_fp16";
    auto denseResourceAttr = DenseResourceElementsAttr::get(
            llvm::cast<ShapedType>(constant_type), dense_name, std::move(blob));

    std::vector<NamedAttribute> attrs_2;
    attrs_2.push_back(builder.getNamedAttr("layout_str", builder.getStringAttr("Tensor")));
    attrs_2.push_back(builder.getNamedAttr("values", dyn_cast<ElementsAttr>(denseResourceAttr)));
    auto constantOp =
        builder.create<tx8be::ConstantOp>(loc, constant_type, ValueRange{}, attrs_2);

    // epsilon op
    auto epsilon_type = RankedTensorType::get({1}, builder.getF32Type());
    std::vector<char> epsilon_fp32(1*4, 0);

    AsmResourceBlob::DeleterFn epsDeleter = {};
    AsmResourceBlob eps_blob(
        llvm::ArrayRef(
            static_cast<const char *>(epsilon_fp32.data()),
            epsilon_fp32.size() * sizeof(char)), 
        sizeof(uint32_t), std::move(epsDeleter), false);

    dense_name = "epsilon_fp32";
    auto epsdenseResourceAttr = DenseResourceElementsAttr::get(
            llvm::cast<ShapedType>(epsilon_type), dense_name, std::move(eps_blob));

    attrs_2.clear();
    attrs_2.push_back(builder.getNamedAttr("layout_str", builder.getStringAttr("Tensor")));
    attrs_2.push_back(builder.getNamedAttr("values", dyn_cast<ElementsAttr>(epsdenseResourceAttr)));
    auto epsilonOp =
        builder.create<tx8be::ConstantOp>(loc, epsilon_type, ValueRange{}, attrs_2);

    // RmsNormOP
    tx8be::ParallelAttr chip_parallel;
    tx8be::ParallelAttr tile_parallel;
    tx8be::DevAttr      dev_info;
    tx8be::RMSNormOp RMSNormOp = builder.create<tx8be::RMSNormOp>(loc, output_type,
        inputOp.getOutput(), constantOp.getResult(), epsilonOp.getResult(), "NTensor", chip_parallel, tile_parallel, dev_info);

    // OutputOp
    attrs.clear();
    attrs.push_back(builder.getNamedAttr("layout_str", builder.getStringAttr("NTensor")));

    auto outputOp = builder.create<tx8be::OutputOp>(loc, output_type, ValueRange{RMSNormOp.getResult()}, attrs);

    builder.create<mlir::func::ReturnOp>(loc, outputOp.getResult());

    if (failed(verify(module))) {
        llvm::outs() << "verification failed\n";
        //return;
    }

    llvm::outs() << "dump module:\n";
    module.dump();
}


int main() { 
    init(); 
}
