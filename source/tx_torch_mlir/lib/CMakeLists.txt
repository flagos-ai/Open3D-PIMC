add_subdirectory(Dialect)
add_subdirectory(CAPI)
add_subdirectory(Conversion)
add_subdirectory(Interfaces)
if(NOT TORCH_MLIR_BUILD_FRONTEND_ONLY)
  add_subdirectory(Tx8be)
endif()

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
  MLIRSupport

  # MLIRLinalgDialect

  # Dialects.
  TorchMLIRTorchDialect
  TorchMLIRTorchUtils
  TX8MLIRTx8beDialect
  TorchMLIRTorchConversionDialect

  # Dialect passes.
  TorchMLIRTorchPasses

  # Conversion passes.
  TorchMLIRConversionPasses
)

if(TORCH_MLIR_ENABLE_TOSA)
  list(APPEND LinkedLibs MLIRTosaDialect)
endif()

add_mlir_library(TorchMLIRInitAll
  InitAll.cpp

  LINK_LIBS PUBLIC
  ${LinkedLibs}
)

torch_mlir_target_includes(TorchMLIRInitAll)
