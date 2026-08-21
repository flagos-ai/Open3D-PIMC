#-------------------------------------------------------------------------------
# Tx8beInProcCompile — in-process driver around the tx8be-mlir install dir.
# Encapsulates every quirk of consuming that install (include paths, compile
# defs, --no-as-needed wrapping, RPATH) so any consumer (CLI tool, Python
# extension, future C++ caller) only has to link one target.
#-------------------------------------------------------------------------------

if(NOT TX8BE_MLIR_FOUND)
  message(STATUS "Skipping Tx8beInProcCompile: tx8be-mlir install dir not found "
                 "(set -DTX8BE_MLIR_INSTALL_DIR=<path> to enable).")
  return()
endif()

set(_OPLIB_CMODEL_ROOT
    "${CMAKE_SOURCE_DIR}/../../compiler/tx8be-oplib/release/cmodel")
get_filename_component(_OPLIB_CMODEL_ROOT "${_OPLIB_CMODEL_ROOT}" ABSOLUTE)
set(_OPLIB_CMODEL_INC "${_OPLIB_CMODEL_ROOT}/include")
set(_OPLIB_CMODEL_LIB "${_OPLIB_CMODEL_ROOT}/lib")

if(NOT EXISTS "${_OPLIB_CMODEL_INC}/json_common.h")
  message(WARNING
    "Tx8beInProcCompile: json_common.h not found at ${_OPLIB_CMODEL_INC}/ — "
    "build tx8be-oplib first. Skipping this target.")
  return()
endif()

set(_SPDLOG_INC
    "${TX8BE_MLIR_INSTALL_DIR}/../../3rd_party/spdlog/include")
get_filename_component(_SPDLOG_INC "${_SPDLOG_INC}" ABSOLUTE)
if(NOT EXISTS "${_SPDLOG_INC}/spdlog/spdlog.h")
  message(WARNING
    "Tx8beInProcCompile: spdlog headers not at ${_SPDLOG_INC} — skipping.")
  return()
endif()

# Transitive-only runtime SOs (oplib + spdlog) that the demo source doesn't
# name directly. We wrap them in --no-as-needed below so the linker keeps
# DT_NEEDED entries on consumers.
set(_runtime_only_libs)
foreach(_so librcsbe_op_cmodel.so libneuralcore_qemu.so libjsoncpp.so)
  set(_path "${_OPLIB_CMODEL_LIB}/${_so}")
  if(EXISTS "${_path}")
    list(APPEND _runtime_only_libs "${_path}")
  endif()
endforeach()
set(_spdlog_lib "${TX8BE_MLIR_INSTALL_DIR}/../lib/libspdlog.so")
get_filename_component(_spdlog_lib "${_spdlog_lib}" ABSOLUTE)
get_filename_component(_spdlog_lib_dir "${_spdlog_lib}" DIRECTORY)
if(EXISTS "${_spdlog_lib}")
  list(APPEND _runtime_only_libs "${_spdlog_lib}")
endif()

set(_link_extras)
if(_runtime_only_libs)
  list(APPEND _link_extras "-Wl,--no-as-needed" ${_runtime_only_libs} "-Wl,--as-needed")
endif()

# Combined RPATH covering install/lib + oplib cmodel/lib + spdlog dir.
set(_rpath "${TX8BE_MLIR_LIBRARY_DIR}" "${_OPLIB_CMODEL_LIB}")
if(_spdlog_lib_dir AND NOT _spdlog_lib_dir STREQUAL "${TX8BE_MLIR_LIBRARY_DIR}")
  list(APPEND _rpath "${_spdlog_lib_dir}")
endif()
list(JOIN _rpath ":" TX8BE_INPROC_RPATH)

#-------------------------------------------------------------------------------
# The library itself: static, so the Python pybind extension can embed it
# (the heavy SOs still end up as direct NEEDED on the extension via the
# link_extras below).
#-------------------------------------------------------------------------------
add_library(Tx8beInProcCompile STATIC
  Tx8beInProcCompile.cpp
)

# Source-side props
# _OPLIB_CMODEL_INC and _SPDLOG_INC are PUBLIC because rcs/* headers include
# "json_common.h" and "spdlog/*" unqualified — any consumer that pulls in
# install/include/rcs*/... transitively needs these on its compile line too.
target_include_directories(Tx8beInProcCompile
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_OPLIB_CMODEL_INC}"
    "${_OPLIB_CMODEL_INC}/oneapi"
    "${_SPDLOG_INC}"
)

# Match the install's ABI exactly.
target_compile_definitions(Tx8beInProcCompile PUBLIC
  BUILD_WITH_RCS1_ONLY
  SPDLOG_COMPILED_LIB
  SPDLOG_SHARED_LIB
)

set_target_properties(Tx8beInProcCompile PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Link surface. PUBLIC so consumers (CLI tool, pybind ext) inherit the
# --no-as-needed-wrapped transitive SOs + the RPATH-encoded SO directories.
target_link_libraries(Tx8beInProcCompile
  PUBLIC
    MLIRIR
    MLIRSupport
    MLIRParser
    MLIROptLib
    MLIRFuncDialect
    tx8be_mlir::RCSMLIRCommon
    tx8be_mlir::RCSMLIRRcs1
    tx8be_mlir::RCSMLIRRcs2
    tx8be_mlir::RCSMLIRRcs
    ${_link_extras}
)

# Export the RPATH list as a cache var so consumers can pick it up without
# duplicating the path discovery logic.
set(TX8BE_INPROC_RPATH "${TX8BE_INPROC_RPATH}" CACHE INTERNAL
    "Runtime search path covering tx8be-mlir install/lib + tx8be-oplib + spdlog")
