# 自动构建脚本说明

1. 在外部下载好tx_torch_mlir和tx81工程;

2. 进入tx_torch_mlir/scripts/build_develop_environment.sh，修改TX_TORCH_MLIR和TX81_BACKEND默认配置，挂载容器之用。

3. 在tx_torch_mlir目录下运行 ./scripts/build_develop_environment.sh 会完成 容器构建、虚拟环境创建、pip包安装、工程编译、测试。


