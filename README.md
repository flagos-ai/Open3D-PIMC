# Base Libraries and Tools

## 1. 二进制开发包说明
  * 从 [Release 页面](http://wgitlab.tsingmicro.com/flagos/pimc/-/releases) 下载所有的 whl 文件和 tgz 文件，将 tgz 文件解压在 third_party 目录下。
  * third_party 目录下包含了本项目依赖的二进制开发包、编译及运行时的相关依赖库等:
    1. raops-xxx.whl: 高性能算子库。
    2. torch_raisa-xxx.whl: PyTorch 针对清微硬件的扩展，和 cuda 使用类似，支持 torch.raisa.xxx 的调用。
    3. raisa_inductor-xxx.whl: torch compiler 的自定义后端，支持 FX Graph 的图管理和 runtime。
    4. tx_torch_mlir-xxx.whl: torch-mlir 针对清微硬件的扩展实现，支持FX Graph 到 tx8be-mlir 的 lowering。
    5. vllm_raisa-xxx.whl: 清微的 vllm 插件实现，支持模型在清微硬件上的推理。
    6. cmodel: cmodel 相关依赖库，运行时需要。
    7. llvm-toolchain: 自定义扩展的 risc-v 编译器。
    8. tx8be-mlir: 清微图编译器组件。
    

  * 开发包安装:
      ```
      pip install xxx.whl
      ```

## 2. 源代码
  * source 目录存放项目的源代码，包含三个目录：
    1. raisa-inductor 是 torch compiler 的自定义后端。
    2. vllm-raisa 是 vllm 插件。
    3. tx_torch_mlir 是 torch-mlir 的插件，支持 FX graph -> torch-mlir -> tx8be mlir 的转换。

## 3. 环境设置
    ```
    source envsetup.sh
    ```

## 4. 代码编译

### 4.1 raisa-inductor
  ```
  cd raisa-inductor
  pip install vllm==0.20.0
  pip install torch==2.12.0
  pip install torchvision==0.27.0
  python setup.py bdist_wheel
  ```
### 4.2 vllm-raisa
  ```
  cd vllm-raisa
  pip install -r requirements-raisa.txt
  pip install setuptools_scm
  pip install -e . --no-build-isolation
  ```
### 4.3 tx_torch_mlir/
  * build
    ```
    source scripts/regression_front.sh
    build_torch_mlir_front
    ```
  * build wheel
    ```shell
    TORCH_MLIR_PYTHON_PACKAGE_VERSION=0.0.1 python setup.py bdist_wheel
    pip install dist/tx_torch_mlir-0.0.1-cp310-cp310-linux_x86_64.whl
    ```


## 5. 测试 
  * demo
    1. demo/test_compiler.py: 针对 torch 构建的自定义网络，基于自定义的后端 raisa-inductor 通过 torch.compile 实现的图捕获及 lowering、runtime 等。
    2. 编译产物保存至 `~/.cache/raisa-inductor` 目录下，可以通过 `RAISA_INDUCTOR_CACHE_ROOT` 指定编译产物的保存路径。
    3. 通过环境变量 `RAISA_INDUCTOR_DISABLE_COMPILE_CACHE` 禁用图缓存功能，默认为False。
      ```
      python demo/test_compiler.py
      ```

  * 通过 vllm-raisa 跑 LLM
      ```
      SPIKE_LOG_LEVEL=3 python raisa_test/test_model_offline.py --model-id path/to/Qwen3-8B --batch 1 --input-length 7 --max_new_tokens 1 --tp_size 1 --disable_eager
      ```

