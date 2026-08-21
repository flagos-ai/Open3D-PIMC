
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

from typing import Union, Optional, Tuple
from torch_mlir import ir 
from torch_mlir.dialects import torch as torch_d
from torch_mlir.extras.fx_importer import FxImporter

from torch_mlir.compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
)

# print(torch.__version__)
# print(torch.version.cuda)

# class TestFp8Gemm(nn.Module):
#     def __init__(self):
#         super().__init__()

#     def forward(self, input_, other) -> torch.Tensor:
#         output = torch.matmul(input_,other)
#         return output
class BaseOperator(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()
        self.qdtype = torch.float32
        self.qint = torch.int64
        self.fdtype = None
        self.native_mode = False
        self.disable_quant = False

    def quantize_weight_by_channel(self, weight_ori, trans=True, tp=1, scale=None, bit=8):
        """
        matmul:[b, m, k] * [b, k, n] -> [b, m, n]
        linear(need trans=True):
            input:[*, k]
            weight:[n, k]
            output:[*, n]
        conv1d:
            weight:[out_channel, in_channel, kernel_size]
        conv2d:
            weight:[out_channel, in_channel, kernel_size, kernel_size]
        """
        assert bit in [4, 8], "weight width only support [4,8]"
        weight = weight_ori.to(torch.float32)
        w_dim = weight_ori.dim()
        weight_org_shape = weight_ori.shape
        out_feature = weight_org_shape[0]
        max_pos = 127
        max_neg = -128

        if bit == 4:
            max_pos = 7
            max_neg = -8

        if trans:
            # weight 为3维4维或者5维代表卷积权重
            if w_dim in CONV_WEIGHT_DIM_TO_FUNC:
                weight = weight.view(out_feature, -1)
            weight = torch.transpose(weight, 0, 1)

        if scale is not None:
            w_scale = torch.tensor(scale, device=weight.device).reshape(-1, out_feature)
        else:
            max_c = weight.flatten(0, -2).abs().reshape(tp, -1, out_feature).amax(dim=1)
            w_scale = max_c / max_pos
        max_scale = torch.max(w_scale)
        # 计算各channel scale与最大scale的比例，为避免q值异常极小的scale替换为最大scale
        scale_ratio_per_channel = w_scale / max_scale
        w_scale = torch.where(scale_ratio_per_channel < 1e-4, max_scale, w_scale)

        qweight = (
            torch.clamp(torch.div(weight.reshape(tp, -1, out_feature), w_scale.unsqueeze(1)).round(), max_neg, max_pos)
            .flatten(0, 1)
            .to(torch.int8)
        )
        if trans:
            qweight = torch.transpose(qweight, 0, 1)
        qweight = qweight.view(weight_org_shape)

        return qweight, w_scale.squeeze(0)

    def asym_post_process(self, x, q, zp):
        # output = x.to(torch.float64) / 2**q
        # output = clamp_int(torch_round(output), 9, is_int=True)
        # 对齐硬件定点舍入逻辑: 等价上述过程
        x = x.to(torch.int64)
        mask = (1 << q) - 1 # 小数部分的掩码（低q位为1）
        din0 = x >> q  # 整数部分（右移q位）
        din1 = (x & mask) << (31 - q) # 小数部分左移到高位
        # 最高位为0（正数）且小数部分的最高位为1（≥0.5）
        flag_pos = ((x & (1 << 32)) == 0) & ((din1 & (1 << 30)) > 0)
        # 最高位为1（负数）、小数部分最高位为1（≥0.5）且小数部分其余位不全为0（>0.5）
        flag_neg = ((x & (1 << 32)) > 0) & ((din1 & (1 << 30)) > 0) & ((din1 & ((1 << 30) - 1)) > 0)
        x_rnd = torch.where(flag_pos | flag_neg, din0 + 1, din0)
        output = clamp_int(x_rnd, 9, is_int=True)

        output = output + zp
        output = clamp_int(output, 8, is_int=True)
        output = output.to(self.fdtype)
        return output

    @classmethod
    def pre_observer_node(cls, node, graph_module, idx=0):
        if node.args[idx].op != "call_module" or node.args[idx].type != "observer":
            raise RuntimeError(f"node.name:{node.name} the {idx} input is not a observer!")

        named_modules = dict(graph_module.named_modules())
        pre_observer = named_modules[node.args[idx].target]
        return pre_observer

    @classmethod
    def post_observer_node(cls, node, graph_module):
        named_modules = dict(graph_module.named_modules())
        if list(node.users)[0].op != "call_module":
            raise TypeError(f"node {node.name}'s output type error")
        if list(node.users)[0].type != "observer":
            module = named_modules[list(node.users)[0].target]
            if isinstance(module, (nn.ReLU, nn.ReLU6)):
                next_node = list(list(node.users)[0].users)[0]
                post_observer = named_modules[next_node.target]
                return post_observer
            raise TypeError(f"node {node.name}'s output type error")
        post_observer = named_modules[list(node.users)[0].target]
        return post_observer

    def run_mode_is_quant(self):
        if hasattr(self, "run_mode") and self.run_mode == "quant":
            return True
        return False

    def parse_bit_width(self, quant_mode):
        numbers = re.findall(r"\d+", quant_mode)
        weight_bit = int(numbers[0])
        input_bit = int(numbers[1])
        return weight_bit, input_bit


def cast_fpx(tensor, bit=8):
    # w8a8 只需 bit=8 -> float8_e4m3fn；.to 完成 round-to-nearest
    if bit == 8:
        return tensor.to(torch.float8_e4m3fn)
    raise NotImplementedError(f"cast_fpx 暂不支持 bit={bit}")


class FP8Linear(BaseOperator):
    def __init__(self, mod, input_scale=None, weight_block_size=0, activation_block_size=0, quant_mode="w8a8"):
        super().__init__()
        self.input_scale = torch.nn.Parameter(input_scale, requires_grad=False)
        self.input_scale_inv = None
        self.quant_mode = quant_mode
        self.weight_block_size = weight_block_size  # -1：by-channel, 0: by-tensor, >0: by-block
        self.activation_block_size = activation_block_size  # -1：by-token, 0: by-tensor, >0: by-block
        self.weight_bit, self.input_bit = self.parse_bit_width(quant_mode)

        if input_scale is not None:
            self.input_scale_inv = torch.nn.Parameter(input_scale.reciprocal(), requires_grad=False)

        if hasattr(mod, "weight_scale"):
            w_scale = mod.weight_scale.detach().to(mod.weight.device).to(mod.weight.dtype)
            w_data = mod.qweight.detach().to(mod.weight.device)
        else:
            w_data, w_scale = self.quant_fpx_tensor(
                mod.weight.detach(), block_size=self.weight_block_size, bit=self.weight_bit
            )
        self.weight_scale = torch.nn.Parameter(w_scale, requires_grad=False)
        self.weight = torch.nn.Parameter(w_data.T, requires_grad=False)
        self.bias = mod.bias
        if self.bias is not None:
            self.bias = torch.nn.Parameter(self.bias, requires_grad=False)

    def get_finfo(self, bit):
        if bit == 8:
            max_pos = torch.finfo(torch.float8_e4m3fn).max
            ebits = 4
            mbits = 3
        else:
            max_pos = 6
            ebits = 2
            mbits = 1

        return max_pos, ebits, mbits

    def _get_name(self):
        return f"FP8Linear{self.quant_mode.upper()}"

    def polish(self):
        pass

    def quant_fpx_tensor(self, tensor, block_size=0, bit=8):
        ori_dtype = tensor.dtype
        max_pos, _, _ = self.get_finfo(bit)

        if block_size == 0:
            fp_scale = torch.abs(tensor).max() / max_pos
        elif block_size == -1:
            fp_scale = torch.abs(tensor).amax(-1, keepdim=True) / max_pos
        else:
            tensor_ori_shape = tensor.shape
            assert tensor_ori_shape[-1] % block_size == 0

            scale_ori_shape = [*tensor.shape[:-1], int(tensor_ori_shape[-1] // block_size)]
            tensor = tensor.reshape(-1, block_size)
            fp_scale = torch.abs(tensor).amax(-1, keepdim=True) / max_pos

        scale_inv = fp_scale.reciprocal()
        hp_tensor = tensor * scale_inv
        hp_tensor = torch.clamp(hp_tensor, -max_pos, max_pos)
        fp_data = cast_fpx(hp_tensor, bit).to(ori_dtype)
        if block_size > 0:
            fp_data = fp_data.view(tensor_ori_shape)
            fp_scale = fp_scale.view(scale_ori_shape)  # pylint: disable=E0601

        return fp_data, fp_scale

    def forward(self, x):
        ori_dtype = x.dtype

        if self.input_scale.numel() > 0:
            max_pos, _, _ = self.get_finfo(self.input_bit)
            hp_tensor = x * self.input_scale_inv
            hp_tensor = torch.clamp(hp_tensor, -max_pos, max_pos)
            x_data = cast_fpx(hp_tensor, self.input_bit).to(ori_dtype)
            x_scale = self.input_scale
        else:
            x_data, x_scale = self.quant_fpx_tensor(x, bit=self.input_bit, block_size=self.activation_block_size)
            # print(x_scale.shape)

        weight_scale = self.weight_scale
        weight = self.weight
        x_data = x_data.reshape(-1, x_data.shape[-1])

        if self.weight_block_size > 0:
            split_num = int(weight.shape[0] // self.weight_block_size)
            o_float = 0
            for i in range(split_num):
                tmp_data = x_data[..., self.weight_block_size * i : self.weight_block_size * (i + 1)]
                tmp_data_scale = x_scale[..., i : (i + 1)] if x_scale.numel() != 1 else x_scale
                tmp_weight = weight[self.weight_block_size * i : self.weight_block_size * (i + 1), ...]
                tmp_weight_scale = weight_scale.T[i : (i + 1), ...]
                o_float += torch.mm(tmp_data, tmp_weight) * tmp_weight_scale * tmp_data_scale
        else:
            o_float = torch.mm(x_data, weight) * weight_scale.T * x_scale
            # raise
            # o_float = fp8_gemm(x_data, x_scale, weight.T.contiguous(), weight_scale)
            # print(x_data.shape, weight_scale.shape, x_scale.shape)

        if hasattr(self, "bias") and self.bias is not None:
            o_float += self.bias

        self.output_shape = o_float.shape
        return o_float


# def export_bc_file(module, filename):
#     binary_data = module.operation.get_asm(binary=True)
#     with open(filename, "wb") as f:
#         f.write(binary_data)


# def export_in_subprocess(model_trace, out_dir):
#     try:
#         module = fx.export_and_import(
#             model_trace,
#             output_type=OutputType.TORCH,
#             enable_ir_printing=True,
#             verbose=True,
#         )
#         export_bc_file(module, f"{out_dir}/test_fp8_linear.mlir")
#         print("=" * 20 + "exported_success" + "=" * 20)
#     except Exception as e:
#         print("=" * 20 + "exported_fail" + "=" * 20)
#         print(e)


def run_fp8_linear_test(M, K, N, bias, dtype, device):
    """weight_block_size=-1 (by-channel) + activation_block_size=0 (by-tensor) 的 w8a8 FP8Linear。"""
    torch.manual_seed(0)
    float_linear = nn.Linear(K, N, bias=bias, dtype=dtype, device=device)
    # input_scale 传空张量 -> forward 走动态 per-tensor 激活量化
    fp8_linear = FP8Linear(
        float_linear,
        input_scale=torch.empty(0),
        weight_block_size=-1,
        activation_block_size=-1,
        quant_mode="w8a8",
    ).eval()

    x = torch.randn(3, M, K, dtype=dtype, device=device)
    out = fp8_linear(x)
    ref = float_linear(x).to(out.dtype)

    cos = torch.nn.functional.cosine_similarity(out.flatten().float(), ref.flatten().float(), dim=0).item()
    rel = ((out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)).item()
    print(
        f"activate {tuple(x.shape)} {x.dtype} \n"
        f"out {tuple(out.shape)} {out.dtype} | weight {tuple(fp8_linear.weight.shape)} {fp8_linear.weight.dtype} \n"
        f"weight_scale {tuple(fp8_linear.weight_scale.shape)} {fp8_linear.weight_scale.dtype}| cosine={cos:.6f} rel_err={rel:.4f}"
    )
    assert cos > 0.9, f"FP8Linear 与 float 参考相似度过低: cosine={cos}"

    out_dir = "test_fp8_linear"
    os.makedirs(f"{out_dir}/ref_data", exist_ok=True)
    np.array(x.float().cpu()).tofile(f"{out_dir}/ref_data/in0.bin")
    np.array(out.float().cpu()).tofile(f"{out_dir}/ref_data/out0_ref.bin")

    # prog = torch.export.export(fp8_linear, (x,), strict=False)
    # print("=" * 20 + "exported_program" + "=" * 20)
    # print(prog)
    # export_in_subprocess(prog, out_dir)


def _scaled_mm_demo():
    """原 __main__ 的 CUDA torch._scaled_mm 探索脚本，保留备查（需 H100 + CUDA）。"""

    float8_attrs = [attr for attr in dir(torch) if 'float8' in attr.lower()]
    print("torch 中所有 float8 相关属性:", float8_attrs)

    # input_tensor = torch.randn((2, 3), dtype=torch.float16)
    # other_tensor = torch.randn((3, 4), dtype=torch.float16)
    # matmul = TestFp8Gemm().eval()
    # output_tensor = matmul.forward(input_tensor,other_tensor)

    # print(input_tensor)
    # print(output_tensor)

    device = 'cuda'

    M, K, N = 16, 1024, 512

    # 选择量化配方：'tensorwise' / 'rowwise'
    #   - tensorwise: 整张矩阵共用一个标量 scale
    #   - rowwise   : A 每行一个 scale、B 每列一个 scale
    # 注：blockwise(1x128 / 128x128) 在本机(H100 + torch2.10+cu128)上 cuBLAS 不支持；
    #     block-32 的 MXFP8 需要 Blackwell(sm_100) 硬件，这里都跑不了。
    MODE = 'rowwise'

    # 不能直接用 torch.randn 生成 fp8：normal_kernel_cuda 未实现 Float8_e4m3fn
    # 先用 float32 生成随机数，再转成 fp8。
    # _scaled_mm 在 H100 上的硬性要求：A 行主序，B 列主序(用 (N,K) 生成再 .t())。
    mat_A = torch.randn(M, K, device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
    mat_B = torch.randn(N, K, device=device, dtype=torch.float32).to(torch.float8_e4m3fn).t()

    if MODE == 'tensorwise':
        # 标量(singleton) scale
        a_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
        b_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
    elif MODE == 'rowwise':
        # scale_a 形状 (M, 1)，scale_b 形状 (1, N)，float32 且 contiguous
        a_scale = torch.ones(M, int(K / 128), device=device, dtype=torch.float32)
        b_scale = torch.ones(int(K / 128), int(N / 128), device=device, dtype=torch.float32)
    else:
        raise ValueError(f"不支持的 MODE: {MODE}")

    result = torch._scaled_mm(
        mat_A,
        mat_B,
        scale_a=a_scale,
        scale_b=b_scale,
        out_dtype=torch.bfloat16  # 输出必须是 bf16 或 fp16
    )

    print("------------------------")
    print(f"MODE={MODE}")
    print(a_scale.shape, a_scale.dtype)
    print(result.shape, result.dtype)
    #print(result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="FP8Linear 测试 (weight by-channel / activation by-tensor, w8a8)"
    )
    parser.add_argument("-M", type=int, default=16)
    parser.add_argument("-K", type=int, default=1024)
    parser.add_argument("-N", type=int, default=512)
    parser.add_argument("--bias", action="store_true", help="带 bias")
    parser.add_argument("--dtype", choices=["bf16", "float16", "float32"], default="bf16")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    dtype = {"bf16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    run_fp8_linear_test(args.M, args.K, args.N, args.bias, dtype, args.device)