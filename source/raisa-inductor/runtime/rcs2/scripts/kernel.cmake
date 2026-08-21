cmake_minimum_required(VERSION 3.12)
project(Rcs2Kernel)

if(NOT DEFINED ENV{RCS_DEVICE_TOOLCHAIN})
    message(FATAL_ERROR "Environment variable RCS_DEVICE_TOOLCHAIN is not defined")
endif()
if(NOT DEFINED ENV{RCS_DEVICE_SDK})
    message(FATAL_ERROR "Environment variable RCS_DEVICE_SDK is not defined")
endif()
set(RCS_DEVICE_TOOLCHAIN $ENV{RCS_DEVICE_TOOLCHAIN})
set(RCS_DEVICE_SDK $ENV{RCS_DEVICE_SDK})
execute_process(
    COMMAND git rev-parse --show-toplevel
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE PROJECT_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(BUILD_OUTPUT_DIR ${CMAKE_SOURCE_DIR}/build)

# ============================================
# kernel.so
# ============================================
file(GLOB SRC_FILES "*.c")
execute_process(
	COMMAND python3 -c "import json; d=json.load(open('${CMAKE_SOURCE_DIR}/model_info.json')); print(d['kernel_param'].get('elf_file', '').split('.')[0])"
    OUTPUT_VARIABLE ELF_NAME
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(ELF_NAME STREQUAL "")
    message(FATAL_ERROR "Cannot get the elf_file name from model_info.json")
endif()
set(target ${ELF_NAME})
add_library(${target} SHARED ${SRC_FILES})
set_target_properties(${target} PROPERTIES
    PREFIX ""
    SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY ${BUILD_OUTPUT_DIR}
)
set(CMAKE_C_COMPILER   ${RCS_DEVICE_TOOLCHAIN}/bin/riscv64-unknown-linux-musl-clang)
set(CMAKE_CXX_COMPILER ${RCS_DEVICE_TOOLCHAIN}/bin/riscv64-unknown-linux-musl-clang++)
set(CMAKE_ASM_COMPILER ${RCS_DEVICE_TOOLCHAIN}/bin/riscv64-unknown-linux-musl-clang)
set(CMAKE_OBJCOPY      ${RCS_DEVICE_TOOLCHAIN}/bin/riscv64-unknown-linux-musl-objcopy)
set(CMAKE_OBJDUMP      ${RCS_DEVICE_TOOLCHAIN}/bin/llvm-objdump)
set(CMAKE_SYSROOT      ${RCS_DEVICE_TOOLCHAIN}/sysroot)
set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -nostdlib")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -static")

target_compile_options(${target} PRIVATE
    --sysroot=${CMAKE_SYSROOT}
    -mcpu=tsm-x82
    -fPIC
    -Wgnu-folding-constant
    -Wall
    -O3
    -g0
    -fomit-frame-pointer
    -fno-strict-aliasing
    -fno-builtin
    -ffunction-sections
    -fdata-sections
    -fno-vectorize
    -fno-slp-vectorize
    -mno-implicit-float
    -mllvm -riscv-vreg-rename
)
set(WHOLE_ARCHIVE_START "")# "-Wl,--whole-archive")
set(WHOLE_ARCHIVE_END "")#"-Wl,--no-whole-archive")
# target_link_options(${target} PRIVATE "-Wl,--unique=.rodata.name")
# target_link_libraries(${target} PRIVATE ${WHOLE_ARCHIVE_START} libgcc.a ${WHOLE_ARCHIVE_END})

target_include_directories(${target} PUBLIC
        ${RCS_DEVICE_SDK}/include/common
        ${RCS_DEVICE_SDK}/include/layer
        ${RCS_DEVICE_SDK}/include/support
        ${RCS_DEVICE_SDK}/include/common
        ${RCS_DEVICE_SDK}/include/boards/riscv/andes/include/krt_interface
)
target_link_directories(${target} PUBLIC ${RCS_DEVICE_SDK}/lib)
target_link_libraries(${target} PRIVATE ${WHOLE_ARCHIVE_START} rcs2_oplib zephyr ${WHOLE_ARCHIVE_END})
add_custom_command(TARGET ${target} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:${target}> ${CMAKE_SOURCE_DIR}
)
add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy ${RCS_DEVICE_SDK}/lib/librcs2_oplib.so ${CMAKE_SOURCE_DIR})
# add_custom_command(TARGET ${target} POST_BUILD
#     COMMAND ${CMAKE_OBJDUMP} -d $<TARGET_FILE:${target}>  > "$<TARGET_FILE:${target}>.asm"
# )