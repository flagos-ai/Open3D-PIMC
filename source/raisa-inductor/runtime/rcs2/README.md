# rcs2 runtime

- This is the runtime for code generated from `tx8be-ir`. `src/engine.cpp: Engine` wraps `runtime` and handles loading `kernel.so`, preparing kernel-launch arguments, allocating device memory for weights, loading weight data, and starting inference with `launch`. The basic flow is:
  1. On construction, `Engine` reads `model_info.json` under the `model` directory, then uses it to initialize kernel-launch parameters, allocate and load weight device memory, and load the kernel module. Note that only this model's own module (`kernel.so`) is loaded here. The base library `librcs2_oplib.so` must already be loaded.
  2. The user loads the base library `librcs2_oplib.so`.
  3. The user prepares input data and allocates device memory for inputs and outputs.
  4. Inference is started with `launch` / `launchAsync`. The caller must provide input and output info. Inside `launch`, the input and output device addresses in the launch parameters are updated from the actual device pointers.
  5. The user reads the output data and finishes inference.


## Build
 1. `cmake -S . -B build -DUSING_CMODEL=ON`. For a debug build, add `-DCMAKE_BUILD_TYPE=Debug`. The default is Release.
 2. `cmake --build build`
 3. Multiple pybind11 copies may exist in the environment (system default, oplib, and copies downloaded by other modules), which can confuse pybind11 discovery. If a CMake cache already exists, a rebuild may fail to find pybind11. Delete the `build` directory and compile again.

## Tests
  1. Batch tests with `ctest`: `ctest --test-dir build -V`
  2. Run a single test: `./build/test_xxx`
  3. **For a standalone test, first compile the codegen output into `kernel.so`. `ctest` already integrates these dependencies. For example, `./scripts/compile.sh your.model.dir` generates `kernel.so` and `librcs2_oplib.so` for the given model.**

## File Layout
```
├── CMakeLists.txt
├── README.md
├── scripts
│   ├── compile.sh # kernel compile script; produces kernel.so
│   ├── kernel.cmake # CMake rules for kernel builds
│   └── stream.inc # kernel code dependencies
├── src
│   ├── boot_param.h # kernel launch parameter structs
│   ├── engine.cpp # host runtime wrapper
│   ├── engine.hpp
│   └── tensor.h
├── test
│   ├── artifact-add # codegen sample used for testing: tensor add with shape={2,4}, dtype=float16
│   │   ├── main.c
│   │   ├── main.h
│   │   └── model_info.json
│   ├── test_engine.cpp # Engine tests
│   └── test_helpers.hpp
```
