file(GLOB _sources
          *.cpp
          )

add_mlir_library(TX8MLIRTx8beDialect
  ${_sources}

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/torch-mlir/Dialect/Tx8be

  DEPENDS
  MLIRTx8beOpsIncGen
  MLIRTx8beAttrGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRSupport
)

torch_mlir_target_includes(TX8MLIRTx8beDialect)
