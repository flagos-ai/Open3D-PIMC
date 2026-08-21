# raisa-inductor

# 功能
  - 针对 `torch.compile` 的自定义后端，功能上和 `Inductor` 相似，将 `torch dynamo` 捕获到的图在 TX8 硬件上进行编译并做 `codegen`。


# 说明
 **如果环境中没有 uv，则后续所有命令去掉uv即可，uv命令和pip命令兼容**

# 环境依赖
  - 必选： torch>=2.12.0,
  - 可选：使用 uv 工具来创建虚拟环境（不一定需要使用 uv，如果不是 uv，那么后续的命令中去掉 uv 即可）：
    * uv 安装(需要设置代理)：`curl -LsSf https://astral.sh/uv/install.sh | sh` 或者使用 `pip install uv`
    * `cd raisa-inductor && uv venv`
    * 激活虚拟环境：`source .venv/bin/activate`
  - 安装Torch：`uv pip install torch==<version> --index-url https://download.pytorch.org/whl/cpu -i https://pypi.tuna.tsinghua.edu.cn/simple`


# 代理设置
  - `export http_proxy=http://192.168.100.225:8889 https_proxy=http://192.168.100.225:8889`
  - 需要注意的是只有在使用 pip 进行安装时才需要，部分代码库是会从制品库下载文件，此时需要关闭代理，根据实际情况看是否需要设置
# 编译
  - `cd raisa-inductor`，编译有安装依赖，注意需要设置代理
  - 本地开发环境编译与安装
    * `uv pip install -e .`
  - 编译 whl 包
    * `python -m build --wheel` 或者 `python setup.py bdist_wheel`
    * 编译结果存放在 dist/下面
  - 使用
    * `import raisa_inductor`

# 第三方依赖
  - 依赖 `tx_torch_mlir` 来支持 `graph lowering`:
    * 需要注意的是，当前 master 代码和 tx81 强耦合，需要回退到特定的节点方可编译：`git checkout a98adec6fee4862f6fc775659d6987174c67db4a`
    * 关闭 setup.py 174 行的 "check-torch-mlir"
    * 软链接 llvm_build: `ln -fs ../../compiler/mlir_hlo/tx8be-mlir/3rd_party/llvm_build/build/ externals/llvm-project/build`
    * 编译命令：`python -m build --wheel`
    * 安装：`uv pip install dist/tx_torch_mlir-0.0.1-cp310-cp310-linux_x86_64.whl`
    * 路径：开发阶段需要将tx_torch_mlir repository放在raisa_inductor源码同层目录下
  - 依赖 `tx8be-mlir` 来支持 `graph codegen`，编译需要下载制品库，需要关闭代理:
    * 编译命令：`source scripts/regression.sh && BUILD_WITH_RCS1_ONLY=0 build_be_all_project`
  - 依赖 `tx82-oplib`，使用基础 kernel 库：librcs2_oplib.so 以及 cmodel，risc-v 交叉编译工具链。编译需要下载制品库，需要关闭代理
    * 需要注意的是，在编译 `tx8be-mlir` 时也会编译该仓库，所以如果通过 `tx8be-mlir` 完成了编译，这步可跳过。
    * 编译命令：`source scripts/regression.sh && get_toolchain && build_oplib_for_riscv`
  - 依赖 `torch_raisa` 来获取当前的 stream 以及 device 等信息，同时 `torch_raisa` 又依赖 `raops`:
    * `raops` 编译：`cd txops/tx82/; bash build.sh` 即可编译出 whl 包，位于 `output/install/dist/`下，具体信息见对应工程下的 `README.md`。
    * `torch_raisa` 编译：`cd torch_raisa; bash build.sh` 即可编译出对应 whl 包，位于 `dist` 下，具体信息见对应工程下的 `README.md`。

# 环境变量
  - RAISA_INDUCTOR_CACHE_ROOT：编译产物的存储路径，默认在~/.cache/raisa-inductor下
  - RAISA_INDUCTOR_DISABLE_COMPILE_CACHE：禁用图缓存功能，默认为False
  - RAISA_INDUCTOR_SAVE_FX_GRAPH：保存 raisa_inductor 的 FX Graph 输入，用于调试（默认关闭，设为1开启）
  - RAISA_INDUCTOR_FX_GRAPH_DIR：FX Graph 保存目录，默认为 ./raisa_fx_debug/
  - RAISA_INDUCTOR_SAVE_SUBGRAPH_CODE：分割后的子图调试信息保存（默认关闭，设为1开启）
  - RAISA_INDUCTOR_SUBGRAPH_CODE_DIR：子图调试信息保存目录，默认为 ~/.cache/raisa-inductor/subgraph_debug

# 编译结果 cache
  - 图编译后会将结果保存在 `~/.cache/raisa_inductor/` 路径下，文件名是对应的 hash 值，可通过环境变量 RAISA_INDUCTOR_CACHE_ROOT 来更改保存位置。
  - 默认是打开图编译缓存功能，通过环境变量 RAISA_INDUCTOR_DISABLE_COMPILE_CACHE 来关闭。
# test
  - `cd test` && `python test_xxx`
  - 测试自定义后端的基本功能，确认是否可以正常调用 raisa_backend：`python test_compiler.py`
  - 测试 llm_block 组网功能: `python test_llm_block.py`
  - FX Graph 调试：保存并回放编译输入，跳过 torch.compile/dynamo 直接调试 raisa_inductor
    * 保存：`RAISA_INDUCTOR_SAVE_FX_GRAPH=1 python test/test_compiler.py`
    * 回放：`python test/test_load_fx_graph.py --input ./raisa_fx_debug/fx_graph_0000.pt`
  - 子图调试：保存子图代码、输入输出 Tensor，并对 CPU 和 raisa backend 执行结果对比
    * 保存：`RAISA_INDUCTOR_SAVE_SUBGRAPH_CODE=1 python test/test_compiler.py`
    * 运行：`python ~/.cache/raisa-inductor/subgraph_debug/_test.py`
    * 指定子图：`python ~/.cache/raisa-inductor/subgraph_debug/_test.py --target submod_0`
    * 保存输入/golden 到 artifact：`python .../_test.py --target submod_0 --save-golden`
    * `_test.py` 对每个子图：先用 `submod_N.py` 跑 CPU 参考；对编译过的子图用 `GraphExecutor.from_artifact` 在 raisa backend 上推理，再做精度对比。比对结果按每个输出逐项打印 `PASS`/`FAIL`（按 dtype 容差：fp16/bf16→1e-2、fp32→1e-5、fp64→1e-8）
    * 结果保存：CPU 参考 → `{output}_cpu.pt`，raisa kernel 结果 → `{output}_raisa.pt`
    * `--save-golden`：把 CPU 计算得到的输入/输出（golden）按 artifact 下 `node_0_0/model_info.json` 的 `input_file`/`golden_file` 命名写成原始二进制（默认关闭）
    * 去重：结构 hash 相同的子图（如重复的 transformer 层）只保留第一个的调试信息。`_io_trace.json` 只包含非重复子图

# 目录结构

```
├── raisa_inductor
│   ├── compiler.py              # 自定义后端入口：normalization → passes → split → lowering → runtime
│   ├── graph_manager.py         # GraphManager：normalization, split, caching, lowering, runtime_init
│   ├── custom_ops.py            # 自定义算子注册（my_ops::paged_attention 等）
│   ├── graph_executor.py        # GraphExecutor：运行时推理引擎（torch.fx.GraphModule 子类）
│   │                            # __call__ 按设备分发（_infer_from_cpu / __infer_from_tx8）
│   │                            # from_artifact：从编译产物重建 executor
│   ├── utils/                   # 公共工具包
│   │   ├── __init__.py          # 重新导出所有符号
│   │   ├── _op_helpers.py       # pass/op 助手：_target_name_static, _get_arg
│   │   ├── _graph_hash.py       # 图结构哈希：_graph_structure_hash（忽略 node name）
│   │   ├── _py_codegen.py       # 生成 subgraph 的 Python 测试代码
│   │   └── _debug.py            # 子图调试/测试：save_debug_info、_test.py 生成、二进制 IO 保存、去重
│   ├── passes/
│   │   ├── __init__.py          # PassManager：编排 passes（cleanup → dce → metadata）
│   │   ├── patterns.py          # 算子融合 pattern 定义（search/replace 函数）
│   │   ├── fusion_pass.py       # 算子融合
│   │   ├── comm_ops_pass.py     # 通信算子替换
│   │   └── subgraph_pass.py     # 子图合并：合并 trivial subgraph 减少 subgraph 数量
│   ├── raisa_logger.py          # 自定义日志
│   └── __init__.py
├── runtime/
│   └── rcs2/
│       ├── __init__.py          # 加载 txruntime（自动定位 build/ 下的 .so）
│       ├── src/                 # C++ runtime 源码
│       │   ├── engine.cpp       # Engine：initialize / launch / launchAsync
│       │   ├── engine.hpp       # RCS_ASSERT 宏等
│       │   ├── module.cpp       # pybind11 绑定（txruntime Python 扩展）
│       │   ├── boot_param.h     # D_BootParamHead / D_BootParamTensorInfo
│       │   └── tensor.h         # txDataType_t / MemoryMode / LayoutMode
│       ├── build/               # CMake 产物（txruntime .so + libruntime.so）
│       └── test/
│           └── test_txruntime.py
├── test/
│   ├── test_compiler.py         # raisa_backend 的基本测试
│   ├── test_llm_block.py        # LLM BLOCK 测试，包括图的 Splitting 等功能
│   ├── test_load_fx_graph.py    # FX Graph 回放调试
│   ├── test_torch_raisa.py      # torch_raisa 集成测试
│   ├── utils.py                 # 测试工具（RMSNorm 等）
│   └── __init__.py
├── README.md
├── setup.py
└── pyproject.toml
```