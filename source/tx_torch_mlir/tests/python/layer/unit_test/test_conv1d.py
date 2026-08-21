from cgi import test
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TYPE_CHECKING,
    Union,
    Iterable,
)
import operator
import re
import sympy
import math
from types import NoneType
from dataclasses import dataclass
from types import BuiltinMethodType, BuiltinFunctionType

import torch
from torch import nn
from torch.library import Library, impl, register_fake
from torch.nn.parameter import Parameter
# from torch.fx import (
#     Graph,
#     GraphModule,
#     Node,
# )
import torch.fx as torch_fx
from torch.fx import GraphModule, symbolic_trace
from torch.fx.passes.shape_prop import TensorMetadata
from torch.export.graph_signature import InputSpec as TypingInputSpec
from torch import (
    dtype as TorchDtype,
    FunctionSchema,
)

from torch.fx.node import (
    Argument as NodeArgument,
)

import numpy as np
import os
from torch_mlir import fx


from torch_mlir import ir
from torch_mlir.dialects import torch as torch_d
from torch_mlir.extras.fx_importer import FxImporter

from torch_mlir.compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
)

import torch_mlir.layer.tx_ops


class TestSpecificConv1D(nn.Module):
    """测试特定参数的 Conv1D(与提供的 MLIR 操作一致）"""

    def __init__(self, dtype=torch.float16):
        super().__init__()

        # 从 MLIR 操作中提取的参数
        # (conv1d): Conv1d(8192, 8192, kernel_size=(4,), stride=(1,), padding=(3,), groups=8192, bias=False)
        in_channels = 8192
        out_channels = 8192
        kernel_size = (4)  # [kL]
        stride = (1)       # [sL]
        padding = (3)      # 
        dilation = 1       # 无膨胀
        groups = 8192      # 分组数 (MLIR中group=0表示1)
        bias = False       # 无偏置

        # 创建 Conv1D 层
        self.conv1d = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            dtype=dtype
        )

        # 初始化权重为特定值（可选，这里为了可重现性）
        # self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重为全1,便于验证"""
        self.conv1d.weight.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv1d(x)


def verify_shape_calculation(model, input_shape, out_shape):
    """验证形状推导计算"""
    print("=" * 60)
    print("形状推导验证")
    print("=" * 60)

    # 输入参数
    kernel_size  = model.conv1d.kernel_size[0]    
    weight_shape = (model.conv1d.out_channels, model.conv1d.in_channels, kernel_size)
    stride       = model.conv1d.stride[0]      
    padding      = model.conv1d.padding[0]    
    dilation     = model.conv1d.dilation[0] 

    print(f"输入形状: {input_shape}")
    print(f"权重形状: {weight_shape}")
    print(f"步长: {stride}")
    print(f"填充: {padding}")
    print(f"膨胀: {dilation}")

    # 手动计算输出形状
    batch, _, L_in = input_shape
    C_out, _, _ = weight_shape
    L_out = math.floor((L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)
    calculated_shape = (batch, C_out, L_out)

    print(f"\n计算得到的输出形状: {calculated_shape}")
    print(f"期望的输出形状: {out_shape}")

    if calculated_shape == out_shape:
        print("✓ 形状推导验证通过")
        return True
    else:
        print("✗ 形状推导验证失败")
        return False

def test_conv1d(model, input_tensor, out_shape):
    """测试特定参数的 Conv1D"""
    print("\n" + "=" * 60)
    print("测试特定 Conv1D 参数")
    print("=" * 60)

    # 设置随机种子以便重现
    torch.manual_seed(42)

    print(f"模型参数:")
    print(f"  in_channels: {model.conv1d.in_channels}")
    print(f"  out_channels: {model.conv1d.out_channels}")
    print(f"  kernel_size: {model.conv1d.kernel_size}")
    print(f"  stride: {model.conv1d.stride}")
    print(f"  padding: {model.conv1d.padding}")
    print(f"  dilation: {model.conv1d.dilation}")
    print(f"  groups: {model.conv1d.groups}")
    print(f"  bias: {model.conv1d.bias is not None}")

    print(f"\n输入形状: {input_tensor.shape}")
    # 前向传播
    output_tensor = model(input_tensor)

    print(f"输出形状: {output_tensor.shape}")

    if output_tensor.shape == out_shape:
        print(f"✓ 输出形状验证通过")

        # 额外的验证：计算输出值
        # 由于我们将权重初始化为全1，可以验证输出值
        print(f"\n权重验证:")
        print(f"  权重值范围: [{model.conv1d.weight.min():.4f}, {model.conv1d.weight.max():.4f}]")
        print(f"  所有权重均为1: {torch.allclose(model.conv1d.weight, torch.ones_like(model.conv1d.weight))}")

        # 对于全1权重，输出应该是输入patch的和
        # 输入patch的大小是 3×2×14×14 = 1176
        # 每个输出元素应该是输入对应patch的1176个元素的和
        print(f"\n输出值验证:")
        print(f"  输出值范围: [{output_tensor.min():.4f}, {output_tensor.max():.4f}]")

        return True
    else:
        print(f"✗ 输出形状验证失败: 期望 {out_shape}, 实际 {output_tensor.shape}")
        return False


def export_model(model, input_tensor):
    """导出特定参数的模型到 MLIR"""
    print("\n" + "=" * 60)
    print("导出模型到 MLIR")
    print("=" * 60)

    # 运行推理获取参考输出
    ref_output = model(input_tensor)

    print(f"输入形状: {input_tensor.shape}")
    print(f"输出形状: {ref_output.shape}")

    # 创建测试目录
    test_dir = "test_conv1d" + \
               "/input_" + "_".join(str(ss) for ss in input_tensor.shape)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(f"{test_dir}/ref_data", exist_ok=True)

    # 保存输入输出数据
    np.array(input_tensor.numpy()).tofile(f"{test_dir}/ref_data/in0.bin")
    np.array(ref_output.numpy()).tofile(f"{test_dir}/ref_data/out0_ref.bin")

    # # 保存模型权重（可选）
    # weight_data = model.conv1d.weight.detach().numpy()
    # weight_data.tofile(f"{test_dir}/ref_data/weight.bin")

    print(f"\n保存的数据文件:")
    print(f"  输入: {test_dir}/ref_data/in0.bin")
    print(f"  输出: {test_dir}/ref_data/out0_ref.bin")
    # print(f"  权重: {test_dir}/ref_data/weight.bin")

    # 符号追踪
    traced = symbolic_trace(model)

    # 导出程序
    prog = torch.export.export(
        traced,
        (input_tensor,),
        strict=False
    )

    print("\n导出程序结构:")
    print("-" * 40)
    # print(prog)

    # 转换为MLIR
    try:
        module = fx.export_and_import(
            prog,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )

        print("\n生成的 MLIR 模块:")
        print("-" * 40)
        print(module)

        # 保存MLIR字节码
        def export_bc_file(module, filename):
            binary_data = module.operation.get_asm(binary=True)
            with open(filename, "wb") as f:
                f.write(binary_data)

        mlir_file = f"{test_dir}/test_conv1d.mlir"
        export_bc_file(module, mlir_file)

        print(f"\n✓ MLIR 文件已保存: {mlir_file}")

        # 比较生成的 MLIR 与原始 MLIR 操作的相似性
        print("\n" + "=" * 60)
        print("MLIR 操作比较")
        print("=" * 60)

        # 读取生成的 MLIR 文件
        with open(mlir_file, 'rb') as f:
            mlir_content = f.read()

        # 解码前1000个字节查看操作
        try:
            decoded = mlir_content[:1500].decode('utf-8', errors='ignore')
            print("生成的 MLIR 文件前1500字节:")
            print(decoded)
        except:
            print("无法解码 MLIR 文件内容")

        return True

    except Exception as e:
        print(f"✗ 导出 MLIR 时出错: {e}")
        return False


def create_comprehensive_test():
    """创建全面的测试用例，包含所有参数"""
    batch_size = 1
    test_cases = [
        {
            "name": "特定参数测试",
            "params": {
                "in_channels": 8192,
                "out_channels": 8192,
                "kernel_size": (4),
                "stride": (1),
                "padding": (3),
                "dilation": (1),
                "bias": False,
                "groups": 8192,
                "input_shape": (batch_size, 8192, 100),
                "expected_output": (batch_size, 8192, 103)
            }
        }
    ]

    print("\n" + "=" * 60)
    print("全面测试用例")
    print("=" * 60)

    results = []
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n测试 {i}: {test_case['name']}")
        print(f"参数: {test_case['params']}")

        # 创建模型
        params = test_case['params'].copy()
        input_shape = params.pop('input_shape')
        expected_output = params.pop('expected_output')

        model = nn.Conv1d(**params, dtype=torch.float16)

        # 创建输入
        x = torch.randn(input_shape, dtype=torch.float16)

        # 前向传播
        output = model(x)

        # 验证输出形状
        if output.shape == expected_output:
            print(f"  ✓ 通过: 输出形状 {output.shape} 符合预期")
            results.append(True)
        else:
            print(f"  ✗ 失败: 期望 {expected_output}, 实际 {output.shape}")
            results.append(False)

    return all(results)



def main_fun():
    print("开始测试特定 Conv1D 算子")
    print("=" * 60)

    # 创建模型
    model_type = torch.float16
    conv1d_model = TestSpecificConv1D(dtype=model_type).eval()

    # 创建测试数据，用例数据第一个元组为输入shape, 第二个为输出
    # 可以在最外层list中增加用例
    test_values = [[(1, 8192, 100), (1, 8192, 103)]]

    for test_value in test_values:
        input_shape = test_value[0]
        out_shape = test_value[1]

        is_ok = verify_shape_calculation(conv1d_model, input_shape, out_shape)
        print(f"1. 形状推导验证: {'✓ 通过' if is_ok else '✗ 失败'}")
        if not is_ok:
            return

        input_tensor = torch.randn(input_shape, dtype=model_type)
        is_ok = test_conv1d(conv1d_model, input_tensor, out_shape)
        print(f"2. 特定参数测试: {'✓ 通过' if is_ok else '✗ 失败'}")
        if not is_ok:
            return

        is_ok = export_model(conv1d_model, input_tensor)
        print(f"3. 模型导出: {'✓ 成功' if is_ok else '✗ 失败'}")
        if not is_ok:
            return

    # 4. 运行全面测试
    # is_ok = create_comprehensive_test()
    # print(f"4. 全面测试: {'✓ 通过' if is_ok else '✗ 失败'}")

    print("\n" + "=" * 60)

if __name__ == "__main__":
    main_fun()