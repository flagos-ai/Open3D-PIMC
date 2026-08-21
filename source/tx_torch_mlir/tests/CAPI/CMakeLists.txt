
set(LinkedLibs
  MLIRComplexDialect
  MLIRFuncDialect
  MLIRFuncInlinerExtension
  MLIRIR
  MLIRMLProgramDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTensorInferTypeOpInterfaceImpl
  MLIRSparseTensorDialect
  MLIRSparseTensorUtils
  MLIRSupport
  
  TorchMLIRInitAll
  TorchMLIRTorchPasses

  # Dialects.
  TorchMLIRTorchDialect
  TorchMLIRTorchUtils
  
  MLIRCAPIIR
  TorchMLIRCAPI
)

add_executable(torch-mlir-capi-torch-test "torch.c")

target_link_libraries(torch-mlir-capi-torch-test 
PRIVATE
${LinkedLibs})


