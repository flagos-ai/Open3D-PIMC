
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
  MLIRFuncDialect

  # Dialects.
  TorchMLIRTorchDialect
  TorchMLIRTorchUtils
  TX8MLIRTx8beDialect
)

add_executable(tx8be-build-test "test_tx8be_mlir.cpp")

target_link_libraries(tx8be-build-test 
PRIVATE
${LinkedLibs})

add_executable(tx8be-rmsnorm-test "test_tx8be_rms_norm.cpp")

target_link_libraries(tx8be-rmsnorm-test 
PRIVATE
${LinkedLibs})