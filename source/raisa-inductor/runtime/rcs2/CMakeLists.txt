cmake_minimum_required(VERSION 3.10.0)
project(runtime)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "set build type, default release mode" FORCE)
endif()

find_package(jsoncpp REQUIRED)

set(CMODEL_PATH ${CMAKE_SOURCE_DIR}/../../../../compiler/tx82-oplib/release/cmodel/)
if(DEFINED ENV{TX82_OPLIB_INSTALL_DIR})
    set(CMODEL_PATH $ENV{TX82_OPLIB_INSTALL_DIR})
endif()

set(target ${PROJECT_NAME})
set(SOURCES
    src/engine.cpp
    src/l1_workspace.cpp)
add_library(${target} SHARED ${SOURCES})

target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(${target} PRIVATE jsoncpp_lib)
target_compile_options(${target} PRIVATE -std=c++17 -Werror -fPIC)
if(USING_CMODEL)
    target_compile_definitions(${target} PRIVATE USING_CMODEL)
    target_link_directories(${target} PUBLIC ${CMODEL_PATH}/lib/)
    target_link_libraries( ${target} PUBLIC raisa_sim)
    target_include_directories(${target} PUBLIC ${CMODEL_PATH}/include/include)
endif()


# pybind config
# use system pybind11 first
execute_process(
    COMMAND python -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 REQUIRED)
set(pymodule txruntime)
pybind11_add_module(${pymodule} MODULE ${CMAKE_SOURCE_DIR}/src/module.cpp)
target_link_libraries(${pymodule} PRIVATE ${target})
target_include_directories(${pymodule} PRIVATE ${CMAKE_SOURCE_DIR}/src)
# $ORIGIN RPATH so txruntime.so finds libruntime.so in the same directory
set_target_properties(${pymodule} PROPERTIES
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN"
)


# build test
enable_testing()
add_executable(test_engine test/test_engine.cpp)
target_link_libraries(test_engine PRIVATE ${target})
target_include_directories(test_engine PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_engine PRIVATE -std=c++17 -Werror)
if(USING_CMODEL)
    target_compile_definitions(test_engine PRIVATE USING_CMODEL)
endif()


# ctest config
# build kernel codes and generate the kernel.so and librcs2-oplib.so
add_test(NAME kernel_gen COMMAND bash scripts/compile.sh test/artifact-add WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(kernel_gen PROPERTIES FIXTURES_SETUP test_setup)

# cleaup kernels
add_test(NAME kernel_clean COMMAND  bash -c "rm ${CMAKE_SOURCE_DIR}/test/artifact-add/*.so")
set_tests_properties(kernel_clean PROPERTIES FIXTURES_CLEANUP test_setup)

add_test(NAME test_engine COMMAND test_engine WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(test_engine PROPERTIES FIXTURES_REQUIRED test_setup)
