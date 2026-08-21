add_subdirectory(TorchToTx8be)

add_mlir_library(TorchMLIRConversionPasses
  Passes.cpp

  DEPENDS
  TorchMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRFuncTransforms
  MLIRIR
  MLIRPass
  TorchMLIRTorchToTx8be
  TorchMLIRTorchDialect
)