# Disables generation of "version soname" (i.e. libFoo.so.<version>), which
# causes pure duplication as part of Python wheels.
set(CMAKE_PLATFORM_NO_VERSIONED_SONAME ON)

# The directory at which the Python import tree begins.
# See documentation for `declare_mlir_python_sources`'s ROOT_DIR
# argument.
set(TORCH_MLIR_PYTHON_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/torch_mlir")


# We vendor our own MLIR instance in the `torch_mlir` namespace.
add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=torch_mlir.")

################################################################################
# Sources
################################################################################

declare_mlir_python_sources(TorchMLIRPythonSources)
declare_mlir_python_sources(TorchMLIRPythonExtensions)

declare_mlir_python_sources(TorchMLIRPythonSources.Dialects
  ROOT_DIR "${TORCH_MLIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT TorchMLIRPythonSources
)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT TorchMLIRPythonSources.Dialects
  ROOT_DIR "${TORCH_MLIR_PYTHON_ROOT_DIR}"
  TD_FILE dialects/TorchBinding.td
  SOURCES dialects/torch/__init__.py
  DIALECT_NAME torch
)

declare_mlir_python_sources(TorchMLIRPythonSources.Importers
  ROOT_DIR "${TORCH_MLIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT TorchMLIRPythonSources
  SOURCES
    common/base_config.py
    common/hadamard_utils.py
    common/utils.py
    common/dumper.py
    common/tx_glm_indexer.py
    extras/fx_importer.py
    model/bailing_moe_v2_model.py
    model/deepseek_v3_model.py
    model/deepseek_v4_model.py
    model/deepseek_v4_model_open.py
    model/deepseek_v4_model_share_cache.py
    model/glm5_model.py
    model/minimax_m2_5_model.py
    model/step_3_5_flash_model.py
    model/modeling_llama.py
    model/modeling_qwen3.py
    model/modeling_qwen2_5_vl.py
    model/qwen2_5_vl_model.py
    model/qwen2_vl_model.py
    model/modeling_qwen3_5_moe.py
    model/qwen2_model.py
    model/qwen3_model.py
    model/qwen3_5_text_model.py
    model/qwen3_5_mtp_model.py
    model/qwen3_visiontransformer.py
    model/llama_model.py
    model/chatglm_model.py
    model/internlm2_model.py
    model/baichuan2_model.py
    model/tx8_quant.py
    model/sglang/sgl_qwen2.py
    model/sglang/sgl_qwen3.py
    model/sglang/sgl_deepseek_v3.py
    model/vllm/vllm_bailing_moe_v2.py
    model/vllm/vllm_qwen2.py
    model/vllm/vllm_qwen3.py
    model/vllm/vllm_llama.py
    model/vllm/vllm_deepseek_v3.py
    model/vllm/vllm_internlm2.py
    model/vllm/vllm_qwen2_5_vl.py
    model/vllm/vllm_baichuan2.py
    model/vllm/vllm_qwen2_vl.py
    model/vllm/vllm_qwen3_5_text.py
    model/vllm/vllm_qwen3_5_multimodal.py
    layer/tx_ops.py
    layer/tx_quant_ops.py
    layer/tx_fp8_ops.py
    export/export_baichuan2.py
    export/export_chatglm.py
    export/export_deepseek_v3.py
    export/export_deepseek_v4_share_cache.py
    export/export_deepseek_v4.py
    export/export_deepseek_v3_2.py
    export/export_glm5.py
    export/export_llama.py
    export/export_minimax_m2_5.py
    export/export_qwen2_vl.py
    export/export_qwen2_5_vl.py
    export/export_qwen2.py
    export/export_qwen3_5_llm.py
    export/export_qwen3_5_mtp.py
    export/export_qwen3.py
    export/export_qwen3_visiontransformer.py
    export/export_bailing_moe_v2.py
    export/export_common.py
)

declare_mlir_python_sources(TorchMLIRPythonSources.PublicAPI
  ROOT_DIR "${TORCH_MLIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT TorchMLIRPythonSources
  SOURCES
    compiler_utils.py
    fx.py
    extras/fx_decomp_util.py
    tools/__init__.py
    tools/opt/__init__.py
    tools/opt/__main__.py
)

declare_mlir_python_sources(TorchMLIRSiteInitialize
  ROOT_DIR "${TORCH_MLIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT TorchMLIRPythonSources
  SOURCES
    _mlir_libs/_site_initialize_0.py
)

################################################################################
# Extensions
################################################################################

declare_mlir_python_extension(TorchMLIRPythonExtensions.Main
  MODULE_NAME _torchMlir
  ADD_TO_PARENT TorchMLIRPythonExtensions
  SOURCES
    TorchMLIRModule.cpp
  EMBED_CAPI_LINK_LIBS
    TorchMLIRCAPI
  PRIVATE_LINK_LIBS
    LLVMSupport
)

# In-process tx8be backend compiler binding — exposes
#   torch_mlir._mlir_libs._tx8beCompile.compile_in_memory(module, ...)
# so torch_mlir.compiler_utils.lower_mlir_module(compile_in_memory=True) can
# hand a just-lowered MLIR module straight to the install-dir compile pipeline
# without serializing to disk. Only wired in when Tx8beInProcCompile is
# available (i.e. tx8be-mlir install dir + tx8be-oplib release dir present).
if(NOT TORCH_MLIR_BUILD_FRONTEND_ONLY AND TARGET Tx8beInProcCompile)
  declare_mlir_python_extension(TorchMLIRPythonExtensions.Tx8beCompile
    MODULE_NAME _tx8beCompile
    ADD_TO_PARENT TorchMLIRPythonExtensions
    SOURCES
      Tx8beCompileModule.cpp
    PRIVATE_LINK_LIBS
      Tx8beInProcCompile
  )
endif()

################################################################################
# Generate packages and shared library
# Downstreams typically will not use these, but they are useful for local
# testing.
################################################################################

set(_source_components
  # TODO: Core is now implicitly building/registering all dialects, increasing
  # build burden by ~5x. Make it stop.
  # TODO: Reduce dependencies. We need ExecutionEngine and a bunch of passes
  # for the reference backend, but logically they can be separate. But seemingly
  # the only way to handle that is to create a separate mlir python package
  # tree, which seems excessive.
  MLIRPythonSources
  MLIRPythonExtension.Core
  MLIRPythonExtension.RegisterEverything
  TorchMLIRPythonSources
  TorchMLIRPythonExtensions
  TorchMLIRSiteInitialize
)

# Sources related to optional Torch extension dependent features. Typically
# empty unless if project features are enabled.
if(TORCH_MLIR_ENABLE_PYTORCH_EXTENSIONS)
  list(APPEND _source_components TorchMLIRPythonTorchExtensionsSources)
endif()

add_mlir_python_common_capi_library(TorchMLIRAggregateCAPI
  INSTALL_COMPONENT TorchMLIRPythonModules
  INSTALL_DESTINATION python_packages/torch_mlir/torch_mlir/_mlir_libs
  OUTPUT_DIRECTORY "${TORCH_MLIR_PYTHON_PACKAGES_DIR}/torch_mlir/torch_mlir/_mlir_libs"
  RELATIVE_INSTALL_ROOT ".."
  DECLARED_SOURCES ${_source_components}
)

add_mlir_python_modules(TorchMLIRPythonModules
  ROOT_PREFIX "${TORCH_MLIR_PYTHON_PACKAGES_DIR}/torch_mlir/torch_mlir"
  INSTALL_PREFIX "python_packages/torch_mlir/torch_mlir"
  DECLARED_SOURCES ${_source_components}
  COMMON_CAPI_LINK_LIBS
    TorchMLIRAggregateCAPI
)

# Once add_mlir_python_modules has materialized the per-extension targets,
# apply the in-proc compile library's RPATH to the _tx8beCompile .so so the
# transitive RCSMLIR* / oplib / spdlog SOs are findable at Python import time
# without forcing users to set LD_LIBRARY_PATH.
if(NOT TORCH_MLIR_BUILD_FRONTEND_ONLY AND TARGET TorchMLIRPythonModules.extension._tx8beCompile.dso AND TX8BE_INPROC_RPATH)
  set_target_properties(TorchMLIRPythonModules.extension._tx8beCompile.dso PROPERTIES
    BUILD_RPATH "${TX8BE_INPROC_RPATH}"
    INSTALL_RPATH "${TX8BE_INPROC_RPATH}")
endif()

# Copy torch-mlir-opt binary to _mlir_libs so it is bundled in the wheel
# and reachable from the torch-mlir-opt CLI entry point.
add_dependencies(TorchMLIRPythonModules torch-mlir-opt)
add_custom_command(TARGET TorchMLIRPythonModules POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_FILE:torch-mlir-opt>
    "${TORCH_MLIR_PYTHON_PACKAGES_DIR}/torch_mlir/torch_mlir/_mlir_libs/"
)
