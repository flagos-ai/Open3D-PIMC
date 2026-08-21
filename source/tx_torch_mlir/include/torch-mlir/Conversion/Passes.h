
#ifndef TORCHMLIR_CONVERSION_PASSES_H
#define TORCHMLIR_CONVERSION_PASSES_H

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h"

namespace mlir {
class ModuleOp;

namespace torch {

struct Tx8beLoweringPipelineOptions
    : public PassPipelineOptions<Tx8beLoweringPipelineOptions> {

  Option<int> tensorParallelSize{*this, "tensor-parallel-size",
                                 llvm::cl::desc("Tensor parallel size."),
                                 llvm::cl::init(1)};

  Option<int> chipX{*this, "mesh-chip-x", llvm::cl::desc("Chip x size."),
                    llvm::cl::init(1)};

  Option<int> chipY{*this, "mesh-chip-y", llvm::cl::desc("Chip y size."),
                    llvm::cl::init(1)};
};

/// Registers all torch-mlir conversion passes.
void registerConversionPasses();

/// Registers all torch transformation passes.
void registerTorchConversionPasses();

namespace TorchConversion {

/// Creates a pipeline that lowers from the torch to the Tx8be backend
void createTorchToTx8beBackendPipeline(
    OpPassManager &pm, const Tx8beLoweringPipelineOptions &options);

std::unique_ptr<OperationPass<ModuleOp>> createFuncBackendTypeConversionPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createFinalizingBackendTypeConversionPass();

} // namespace TorchConversion

} // namespace torch
} // namespace mlir

#endif // TORCHMLIR_CONVERSION_PASSES_H