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


class TestSpecificConv3D(nn.Module):
    """测试特定参数的 Conv3D（与提供的 MLIR 操作一致）"""

    def __init__(self, dtype=torch.float16):
        super().__init__()

        # 从 MLIR 操作中提取的参数
        in_channels = 3
        out_channels = 1280
        kernel_size = (2, 14, 14)  # [kD, kH, kW]
        stride = (2, 14, 14)       # [sD, sH, sW]
        padding = 0                # 无填充
        dilation = 1               # 无膨胀
        # groups = 1                 # 分组数 (MLIR中group=0表示1)
        bias = False               # 无偏置

        # 创建 Conv3D 层
        self.conv3d = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            # groups=groups,
            bias=bias,
            dtype=dtype
        )

        # 初始化权重为特定值（可选，这里为了可重现性）
        # self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重为全1，便于验证"""
        self.conv3d.weight.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3d(x)


def verify_shape_calculation():
    """验证形状推导计算"""
    print("=" * 60)
    print("形状推导验证")
    print("=" * 60)

    # 输入参数
    input_shape = (11520, 3, 2, 14, 14)  # [N, C_in, D, H, W]
    weight_shape = (1280, 3, 2, 14, 14)  # [C_out, C_in, kD, kH, kW]
    stride = (2, 14, 14)
    padding = (0, 0, 0)
    dilation = (1, 1, 1)

    print(f"输入形状: {input_shape}")
    print(f"权重形状: {weight_shape}")
    print(f"步长: {stride}")
    print(f"填充: {padding}")
    print(f"膨胀: {dilation}")

    # 手动计算输出形状
    N, C_in, D_in, H_in, W_in = input_shape
    C_out, _, kD, kH, kW = weight_shape
    sD, sH, sW = stride
    pD, pH, pW = padding
    dD, dH, dW = dilation

    D_out = math.floor((D_in + 2 * pD - dD * (kD - 1) - 1) / sD + 1)
    H_out = math.floor((H_in + 2 * pH - dH * (kH - 1) - 1) / sH + 1)
    W_out = math.floor((W_in + 2 * pW - dW * (kW - 1) - 1) / sW + 1)

    calculated_shape = (N, C_out, D_out, H_out, W_out)
    expected_shape = (11520, 1280, 1, 1, 1)

    print(f"\n计算得到的输出形状: {calculated_shape}")
    print(f"期望的输出形状: {expected_shape}")

    if calculated_shape == expected_shape:
        print("✓ 形状推导验证通过")
        return True
    else:
        print("✗ 形状推导验证失败")
        return False


def test_conv3d():
    """测试特定参数的 Conv3D"""
    print("\n" + "=" * 60)
    print("测试特定 Conv3D 参数")
    print("=" * 60)

    # 设置随机种子以便重现
    torch.manual_seed(42)

    # 创建模型
    model = TestSpecificConv3D(dtype=torch.float16).eval()

    # 创建输入张量（与 MLIR 操作中的形状一致）
    batch_size = 11520
    # 注意：为了测试，我们可以使用较小的batch size，但保持其他维度不变
    # 因为11520太大，这里使用较小的值测试
    test_batch_size = 2  # 使用小批量进行测试
    input_tensor = torch.randn(
        (batch_size, 3, 2, 14, 14),
        dtype=torch.float16
    )

    print(f"模型参数:")
    print(f"  in_channels: {model.conv3d.in_channels}")
    print(f"  out_channels: {model.conv3d.out_channels}")
    print(f"  kernel_size: {model.conv3d.kernel_size}")
    print(f"  stride: {model.conv3d.stride}")
    print(f"  padding: {model.conv3d.padding}")
    print(f"  dilation: {model.conv3d.dilation}")
    # print(f"  groups: {model.conv3d.groups}")
    print(f"  bias: {model.conv3d.bias is not None}")

    print(f"\n输入形状: {input_tensor.shape}")

    # 前向传播
    output_tensor = model(input_tensor)

    print(f"输出形状: {output_tensor.shape}")

    # 验证输出形状
    expected_shape = (
        # test_batch_size,
        batch_size,
        1280,  # C_out
        1, 1, 1  # D_out, H_out, W_out
    )

    if output_tensor.shape == expected_shape:
        print(f"✓ 输出形状验证通过")

        # 额外的验证：计算输出值
        # 由于我们将权重初始化为全1，可以验证输出值
        print(f"\n权重验证:")
        print(f"  权重值范围: [{model.conv3d.weight.min():.4f}, {model.conv3d.weight.max():.4f}]")
        print(f"  所有权重均为1: {torch.allclose(model.conv3d.weight, torch.ones_like(model.conv3d.weight))}")

        # 对于全1权重，输出应该是输入patch的和
        # 输入patch的大小是 3×2×14×14 = 1176
        # 每个输出元素应该是输入对应patch的1176个元素的和
        print(f"\n输出值验证:")
        print(f"  输出值范围: [{output_tensor.min():.4f}, {output_tensor.max():.4f}]")

        return True
    else:
        print(f"✗ 输出形状验证失败: 期望 {expected_shape}, 实际 {output_tensor.shape}")
        return False


def export_model():
    """导出特定参数的模型到 MLIR"""
    print("\n" + "=" * 60)
    print("导出模型到 MLIR")
    print("=" * 60)

    # 使用较小的 batch size 以便测试
    test_batch_size = 2
    batch_size = 11520
    input_shape = (batch_size, 3, 2, 14, 14)

    # 创建模型
    model = TestSpecificConv3D().eval()

    # 创建示例输入
    example_input = torch.randn(input_shape, dtype=torch.float16)

    # 运行推理获取参考输出
    ref_output = model(example_input)

    print(f"输入形状: {input_shape}")
    print(f"输出形状: {ref_output.shape}")

    # 创建测试目录
    test_dir = "test_conv3d"
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(f"{test_dir}/ref_data", exist_ok=True)

    # 保存输入输出数据
    np.array(example_input.numpy()).tofile(f"{test_dir}/ref_data/in0.bin")
    np.array(ref_output.numpy()).tofile(f"{test_dir}/ref_data/out0_ref.bin")

    # # 保存模型权重（可选）
    # weight_data = model.conv3d.weight.detach().numpy()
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
        (example_input,),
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
            enable_ir_printing=False,
            verbose=False,
        )

        print("\n生成的 MLIR 模块:")
        print("-" * 40)
        # print(module)

        # 保存MLIR字节码
        def export_bc_file(module, filename):
            binary_data = module.operation.get_asm(binary=True)
            with open(filename, "wb") as f:
                f.write(binary_data)

        mlir_file = f"{test_dir}/test_conv3d.mlir"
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

        return module

    except Exception as e:
        print(f"✗ 导出 MLIR 时出错: {e}")
        return None


def create_comprehensive_test():
    """创建全面的测试用例，包含所有参数"""
    test_batch_size = 2 # 使用小批量s
    batch_size = 11520
    test_cases = [
        {
            "name": "特定参数测试",
            "params": {
                "in_channels": 3,
                "out_channels": 1280,
                "kernel_size": (2, 14, 14),
                "stride": (2, 14, 14),
                "padding": 0,
                "dilation": 1,
                "bias": False,
                "input_shape": (batch_size, 3, 2, 14, 14),
                "expected_output": (batch_size, 1280, 1, 1, 1)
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

        model = nn.Conv3d(**params, dtype=torch.float16)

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


if __name__ == "__main__":

    print("开始测试特定 Conv3D 算子")
    print("=" * 60)

    # 1. 验证形状推导计算
    shape_ok = verify_shape_calculation()

    # 2. 测试特定参数
    if shape_ok:
        test_ok = test_conv3d()
    else:
        test_ok = False

    # 3. 导出模型到 MLIR
    if test_ok:
        module = export_model()
    else:
        module = None

    # 4. 运行全面测试
    comprehensive_ok = create_comprehensive_test()

    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    print(f"1. 形状推导验证: {'✓ 通过' if shape_ok else '✗ 失败'}")
    print(f"2. 特定参数测试: {'✓ 通过' if test_ok else '✗ 失败'}")
    print(f"3. 模型导出: {'✓ 成功' if module is not None else '✗ 失败'}")
    print(f"4. 全面测试: {'✓ 通过' if comprehensive_ok else '✗ 失败'}")

    overall = shape_ok and test_ok and (module is not None) and comprehensive_ok
    print(f"\n总体结果: {'所有测试通过！' if overall else '部分测试失败。'}")

    if overall:
        print("\n生成的测试文件:")
        print("  - test_conv3d/conv3d.mlir")
        print("  - test_conv3d/ref_data/in0.bin")
        print("  - test_conv3d/ref_data/out0_ref.bin")
        # print("  - test_conv3d/ref_data/weight.bin")

    print("=" * 60)
