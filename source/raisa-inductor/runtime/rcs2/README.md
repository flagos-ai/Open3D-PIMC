# rcs2(tx82) runtime

- 这是针对 `tx8be-ir codegen` 后运行时实现，通过 `src/engine.cpp: Engine` 包装了 `runtime`，实现了 `kernel.so` 的加载、`kernel launch` 时的参数准备、权重内存的申请和数据加载、以及 `launch` 启动推理。基本流程是：
  1. `Engine` 构造时读取 `model` 文件夹下的 `model_info.json`，根据该文件初始化 `kernel launche` 时的启动参数、权重设备内存申请和加载、`kernel module` 的加载。需要注意的是这里只加载当前这个模型自身的 `module` 也就是 `kernel.so`，对于基础库 `librcs2_oplib.so` 应该提前被加载。
  2. 用户加载基础库 `librcs2_oplib.so`。
  3. 用户准备输入数据、输入和输出的设备内存申请。
  4. 通过 `launch/launchAsyc` 启动推理，此时需要给定用户的输入、输出信息，并在 `launch` 函数中根据实际的输入和输出设备地址信息更新启动参数(`launch param`)中对应的输入和输出的设备地址。
  5. 用户获取输出数据，结束推理。


## 编译
 1. cmake -S . -B build -DUSING_CMODEL=ON 如果编译 debug 模式，添加：-DCMAKE_BUILD_TYPE=Debug，默认 Release mode
 2. cmake --build build
 3. 因为环境中存在多个 pybind11，系统默认的、tx82-oplib 以及其他模块自行下载的，会导致查询 pybind11 出现混乱，如果已经存在 cmake cache，再次编译时可能会出现找不到 pybind11 错误，此时需要删除 build 文件夹并重新编译即可。

## 测试
  1. 通过 `ctest` 批量测试：`ctest --test-dir build -V`
  2. 单独测试：./build/test_xxx
  3. **需要注意的如果单独测试我们首先应该对 codegen 后的结果完成编译生成 kernel.so。但是ctest都集成了这些依赖项。例如 ./scripts/compile.sh your.model.dir 可以对指定的model生成kernel.so和librcs2_oplib.so**

## 文件结构说明
├── CMakeLists.txt
├── README.md
├── scripts
│   ├── compile.sh # kernel 代码编译脚本，用来生成 kernel.so
│   ├── kernel.cmake # kernel 编译 cmake
│   └── stream.inc # kernel 代码依赖项
├── src
│   ├── boot_param.h # kernel 启动参数结构体信息
│   ├── engine.cpp # host runtime 包装
│   ├── engine.hpp
│   └── tensor.h
├── test
│   ├── artifact-add # 一个 codegen 代码，用来测试，实现 shape={2,4}, dtype=float16 的 tensor add
│   │   ├── main.c
│   │   ├── main.h
│   │   └── model_info.json
│   ├── test_engine.cpp # Engine 测试代码
│   └── test_helpers.hpp
