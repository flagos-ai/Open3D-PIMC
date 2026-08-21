llvm_canonicalize_cmake_booleans(
  MLIR_ENABLE_BINDINGS_PYTHON
  TORCH_MLIR_ENABLE_REFBACKEND
  TORCH_MLIR_ENABLE_STABLEHLO
)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(TORCH_MLIR_TEST_DEPENDS
    TorchMLIRPythonModules
    torch-mlir-opt
)

# 使用预编译 LLVM 时，FileCheck/count/not 的 CMake target 可能不存在
# （这些 target 只在从源码构建 LLVM 时生成），需按条件添加
foreach(_dep FileCheck count not)
  if(TARGET ${_dep})
    list(APPEND TORCH_MLIR_TEST_DEPENDS ${_dep})
  endif()
endforeach()

add_lit_testsuite(check-torch-mlir "Running the torch-mlir regression tests"
        ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${TORCH_MLIR_TEST_DEPENDS}
        )
set_target_properties(check-torch-mlir PROPERTIES FOLDER "Tests")

add_lit_testsuites(TORCH_MLIR ${CMAKE_CURRENT_SOURCE_DIR} DEPENDS ${TORCH_MLIR_TEST_DEPENDS})

