"""
算子测试框架

使用方法:
# 列出所有支持的算子
python test_frame.py --list_ops

# 测试所有算子（每个算子运行所有测试用例）
python test_frame.py --op all

# 测试所有算子（每个算子最多运行2个测试用例）
python test_frame.py --op all --num_tests 2

# 测试所有算子，跳过某些算子
python test_frame.py --op all --skip_ops "embedding"

# 测试所有算子，使用自定义输出目录
python test_frame.py --op all --output_dir "./my_test_results"

# 测试单个算子
python test_frame.py --op linear --num_tests 1

# 使用自定义TX8BE根目录
python test_frame.py --op linear --tx8be_root /data/tianyang/code/toolchain/compiler/mlir_hlo/tx8be-mlir/

目录结构:
tests/python/layer/
├── test_frame.py         # 测试框架主文件（端到端算子验证）
├── utils.py              # BaseTestOp / BaseOpConfig / _resolve_dtype 映射
├── test_op/              # 算子定义供 test_frame.py 使用
│   ├── __init__.py       # 算子注册表 OP_REGISTRY + auto_register_ops()
│   ├── linear.py
│   ├── embedding.py
│   └── ...
├── unit_test/            # 独立单元测试（纯 PyTorch 验证）
│   ├── test_linear.py
│   ├── test_embed.py
│   └── ...

新增算子约定：
1. Config 类名以 Config 结尾，继承 BaseOpConfig
2. TestXxx 类继承 BaseTestOp，设置 CONFIG_CLS = XxxConfig（自动处理 config 类型转换）
3. _init_params / _create_weights 非必须 override（基类提供空实现）
4. forward 必须实现；gen_input_data 符合默认随机生成规则可不 override
5. dtype 字符串统一通过 utils._resolve_dtype() 映射为 torch.dtype

另外需要注意：端到端的测试用例依赖tx8be-mlir的后端仓库，需要手动在执行test_frame.py的终端界面: source bemlir/scripts/regression.sh ！！！

如遇到 'GLIBCXX_3.4.29' not found 相关的报错：
export PYTHONPATH=$(cd build && pwd)/python_packages/torch_mlir
export LD_LIBRARY_PATH=/login_home/tianyang/anaconda3/envs/torch_mlir/lib/:$LD_LIBRARY_PATH
