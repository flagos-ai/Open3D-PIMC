add_mlir_conversion_library(TorchMLIRTorchToTx8be
  TorchToTx8be.cpp
  PageWGraphIOPasses.cpp
  EliminateReshapeBeforeReduce.cpp
  BackendTypeConversion.cpp
  BackendTypeConversionPasses.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/torch-mlir/Conversion/TorchToTx8be

  DEPENDS
  TorchMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRComplexDialect
  TX8MLIRTx8beDialect
  TorchMLIRTorchDialect
  TorchMLIRTorchConversionDialect
  MLIRFuncTransforms
  MLIRMemRefTransforms
  TorchMLIRTorchPasses
  MLIRShapeInferenceOpInterface
)

torch_mlir_target_includes(TorchMLIRTorchToTx8be)