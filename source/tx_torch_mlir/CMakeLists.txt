#-------------------------------------------------------------------------------
# 工程设置与全局变量
#-------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.12)

if(POLICY CMP0068)
  cmake_policy(SET CMP0068 NEW)
  set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)
endif()

if(POLICY CMP0075)
  cmake_policy(SET CMP0075 NEW)
endif()

if(POLICY CMP0077)
  cmake_policy(SET CMP0077 NEW)
endif()

if(POLICY CMP0116)
  cmake_policy(SET CMP0116 OLD)
endif()

project(test-mlir LANGUAGES CXX C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

option(TORCH_MLIR_BUILD_FRONTEND_ONLY "Build frontend only, without tx8be-mlir backend dependency" OFF)

include(CMakeDependentOption)

# 优先使用 cache（-D 参数）或环境变量传入的 LLVM_DIR / MLIR_DIR；
# 两者都未设置时由 find_package 报错。典型流程是在调用 cmake 前先
# source scripts/regression.sh，其会自动将 LLVM_DIR 指向后端预编译 LLVM。
#
# 约定：LLVM_DIR 可以是以下两种形式之一：
#   (a) 预编译根目录（含 build/lib/cmake/llvm/LLVMConfig.cmake）
#   (b) 直接包含 LLVMConfig.cmake 的 cmake 子目录
# find_package(LLVM) 需要 (b) 形式，因此检测 (a) 并自动转换。
if(NOT DEFINED LLVM_DIR)
  if(DEFINED ENV{LLVM_DIR})
    set(LLVM_DIR "$ENV{LLVM_DIR}")
  endif()
endif()
if(EXISTS "${LLVM_DIR}/build/lib/cmake/llvm/LLVMConfig.cmake")
  set(LLVM_DIR "${LLVM_DIR}/build/lib/cmake/llvm")
endif()

if(NOT DEFINED MLIR_DIR)
  if(DEFINED ENV{MLIR_DIR})
    set(MLIR_DIR "$ENV{MLIR_DIR}")
  else()
    # 默认：llvm cmake 目录的同级 mlir 子目录（均位于 build/lib/cmake/ 下）
    set(MLIR_DIR "${LLVM_DIR}/../mlir")
  endif()
endif()

#-------------------------------------------------------------------------------
# tx8be-mlir 预编译 install 目录
#
# 同仓库的 compiler/mlir_hlo/tx8be-mlir 构建产物位于 build/install/，
# 内含 include/（rcs/、rcs1/、rcs2/、infra/、...）与 lib/
# （libRCSMLIR*.so、libRcsbeModelLib.so）。这里把该 install 目录暴露给
# 本工程，使其 include/ 与 lib/ 在行为上等同于
# tx_torch_mlir/include 和 tx_torch_mlir/lib —— 本工程源码可以
# `#include "rcs1/..."`，target 也可以链接这些 IMPORTED 库。
#
# 可通过 -DTX8BE_MLIR_INSTALL_DIR=/abs/path 或环境变量覆盖。
#-------------------------------------------------------------------------------
if(NOT TORCH_MLIR_BUILD_FRONTEND_ONLY)
if(NOT DEFINED TX8BE_MLIR_INSTALL_DIR)
  if(DEFINED ENV{TX8BE_MLIR_INSTALL_DIR})
    set(TX8BE_MLIR_INSTALL_DIR "$ENV{TX8BE_MLIR_INSTALL_DIR}")
  else()
    set(TX8BE_MLIR_INSTALL_DIR
        "${CMAKE_SOURCE_DIR}/../../compiler/mlir_hlo/tx8be-mlir/build/install")
  endif()
endif()
get_filename_component(TX8BE_MLIR_INSTALL_DIR "${TX8BE_MLIR_INSTALL_DIR}" ABSOLUTE)
set(TX8BE_MLIR_INSTALL_DIR "${TX8BE_MLIR_INSTALL_DIR}" CACHE PATH
    "指向 compiler/mlir_hlo/tx8be-mlir/build/install（含 include/ 和 lib/）")

set(TX8BE_MLIR_INCLUDE_DIR "${TX8BE_MLIR_INSTALL_DIR}/include")
set(TX8BE_MLIR_LIBRARY_DIR "${TX8BE_MLIR_INSTALL_DIR}/lib")

# install 规则不会拷贝 TableGen 生成的 *.h.inc 文件（仅拷贝手写的 .h），
# 但部分 install 的头文件会间接 #include 这些 .inc 文件。
# 因此回退到同级 build/include/ 目录查找生成的头文件。
# 顺序很重要：先 install（权威头文件优先），再 build/include（补齐生成头）。
get_filename_component(_TX8BE_MLIR_BUILD_DIR "${TX8BE_MLIR_INSTALL_DIR}" DIRECTORY)
set(TX8BE_MLIR_GENERATED_INCLUDE_DIR "${_TX8BE_MLIR_BUILD_DIR}/include")
if(NOT EXISTS "${TX8BE_MLIR_GENERATED_INCLUDE_DIR}")
  set(TX8BE_MLIR_GENERATED_INCLUDE_DIR "")
endif()

if(EXISTS "${TX8BE_MLIR_INCLUDE_DIR}" AND EXISTS "${TX8BE_MLIR_LIBRARY_DIR}")
  set(TX8BE_MLIR_FOUND TRUE)
  message(STATUS "已找到 tx8be-mlir install: ${TX8BE_MLIR_INSTALL_DIR}")
else()
  set(TX8BE_MLIR_FOUND FALSE)
  message(WARNING
    "tx8be-mlir install 目录未找到: ${TX8BE_MLIR_INSTALL_DIR} — "
    "请先构建 tx8be-mlir（产出 build/install/），或通过 "
    "-DTX8BE_MLIR_INSTALL_DIR=<path> 指定路径。"
    "依赖 rcs1/... 头文件或链接 RCSMLIR* 的源文件将无法编译。")
endif()
endif()


if(NOT TORCH_MLIR_PYTHON_PACKAGES_DIR)
  set(TORCH_MLIR_PYTHON_PACKAGES_DIR "${CMAKE_CURRENT_BINARY_DIR}/python_packages")
endif()


# set(pybind11_DIR "/usr/local/lib/python3.10/dist-packages/pybind11")
find_package(pybind11 REQUIRED)

find_package(Python COMPONENTS Interpreter Development REQUIRED)

# set(nanobind_DIR "/usr/local/lib/python3.10/dist-packages/nanobind/cmake")
list(APPEND CMAKE_MODULE_PATH "${nanobind_DIR}")

find_package(nanobind REQUIRED)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "使用 MLIRConfig.cmake 于: ${MLIR_DIR}")
message(STATUS "使用 LLVMConfig.cmake 于: ${LLVM_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# 定义 'lit' 的默认参数，并提供选项供用户覆盖。
set(LIT_ARGS_DEFAULT "-sv")
if (MSVC_IDE OR XCODE)
  set(LIT_ARGS_DEFAULT "${LIT_ARGS_DEFAULT} --no-progress-bar")
endif()
set(LLVM_LIT_ARGS "${LIT_ARGS_DEFAULT}" CACHE STRING "lit 的默认参数")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

# 当前不编译 Python 扩展。需要从 AddMLIRPython 引入大量依赖才能工作。
set(MLIR_ENABLE_BINDINGS_PYTHON ON)

set(TORCH-MLIR_BUILT_STANDALONE ON)
set(BACKEND_PACKAGE_STRING "LLVM ${LLVM_PACKAGE_VERSION}")

set(TORCH_MLIR_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(TORCH_MLIR_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
message(STATUS "正在构建 torch-mlir 工程: ${TORCH_MLIR_SOURCE_DIR}（产物目录: ${TORCH_MLIR_BINARY_DIR}）")

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)

# 把 tx8be-mlir 的 install include/ 视为本工程自己的 include/ —
# 全局添加，使任何 TableGen / 子 CMakeLists.txt 都能直接拿到，
# 无需逐个 target 配置。
if(TX8BE_MLIR_FOUND)
  include_directories(${TX8BE_MLIR_INCLUDE_DIR})
  if(TX8BE_MLIR_GENERATED_INCLUDE_DIR)
    include_directories(${TX8BE_MLIR_GENERATED_INCLUDE_DIR})
  endif()
  link_directories(${TX8BE_MLIR_LIBRARY_DIR})

  # 为每个预编译的共享库建立 IMPORTED target，这样下游可以按名字链接，
  # 而不是依赖 -L 的搜索顺序。每个 target 都是 SHARED + IMPORTED。
  set(_tx8be_iface_incs "${TX8BE_MLIR_INCLUDE_DIR}")
  if(TX8BE_MLIR_GENERATED_INCLUDE_DIR)
    list(APPEND _tx8be_iface_incs "${TX8BE_MLIR_GENERATED_INCLUDE_DIR}")
  endif()
  foreach(_lib RCSMLIRCommon RCSMLIRRcs1 RCSMLIRRcs2 RCSMLIRRcs RcsbeModelLib)
    set(_so "${TX8BE_MLIR_LIBRARY_DIR}/lib${_lib}.so")
    if(EXISTS "${_so}" AND NOT TARGET tx8be_mlir::${_lib})
      add_library(tx8be_mlir::${_lib} SHARED IMPORTED GLOBAL)
      set_target_properties(tx8be_mlir::${_lib} PROPERTIES
        IMPORTED_LOCATION "${_so}"
        INTERFACE_INCLUDE_DIRECTORIES "${_tx8be_iface_incs}")
    endif()
  endforeach()

  # 确保动态链接器在运行时能找到预编译的 .so（torch-mlir-opt、测试等），
  # 无需额外设置 LD_LIBRARY_PATH。
  list(APPEND CMAKE_BUILD_RPATH "${TX8BE_MLIR_LIBRARY_DIR}")
  list(APPEND CMAKE_INSTALL_RPATH "${TX8BE_MLIR_LIBRARY_DIR}")
endif()

function(torch_mlir_target_includes target)
  set(_dirs
    $<BUILD_INTERFACE:${MLIR_INCLUDE_DIR}>
    $<BUILD_INTERFACE:${MLIR_GENERATED_INCLUDE_DIR}>
    $<BUILD_INTERFACE:${TORCH_MLIR_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${TORCH_MLIR_BINARY_DIR}/include>
  )
  if(TX8BE_MLIR_FOUND)
    list(APPEND _dirs $<BUILD_INTERFACE:${TX8BE_MLIR_INCLUDE_DIR}>)
    if(TX8BE_MLIR_GENERATED_INCLUDE_DIR)
      list(APPEND _dirs $<BUILD_INTERFACE:${TX8BE_MLIR_GENERATED_INCLUDE_DIR}>)
    endif()
  endif()
  # LLVM 约定：实际 target 可能只是一个 interface，不负责真正编译。
  # 对应的 obj. target（若存在）仅用于编译，不参与 interface 属性。
  # TODO：上游规范化。
  target_include_directories(${target} PUBLIC ${_dirs})
  if(TARGET obj.${target})
    target_include_directories(obj.${target} PRIVATE ${_dirs})
  endif()
endfunction()

# 配置 CMake。
list(APPEND CMAKE_MODULE_PATH ${MLIR_MAIN_SRC_DIR}/cmake/modules)
list(APPEND CMAKE_MODULE_PATH ${LLVM_MAIN_SRC_DIR}/cmake)
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/build_tools/cmake)

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(AddMLIRPython)

add_subdirectory(include)
add_subdirectory(lib)
# add_subdirectory(test)
# add_subdirectory(tests)
add_subdirectory(python)
add_subdirectory(tools)
