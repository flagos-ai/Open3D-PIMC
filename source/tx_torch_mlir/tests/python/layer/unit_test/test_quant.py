import re
import sys
import logging
import torch
from torch import nn
from torch.nn.parameter import Parameter
import torch.nn.functional as F
import torch.distributed as dist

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
from transformers.activations import ACT2FN
import torch_mlir.layer.tx_ops
logger = logging.getLogger(__name__)

def torch_round(value, dtype=32):
    sign_bit_a = torch.ones_like(value)
    sign_bit_b = torch.zeros_like(value)
    sign_bit_b[value < 0] = -2
    sign_bit = sign_bit_a + sign_bit_b
    value = torch.abs(value)
    value = (value + 0.5).to(torch.int64)
    value = value * sign_bit
    if dtype == 32:
        value = value.to(torch.int)
    elif dtype == 64:
        value = value.to(torch.int64)
    else:
        raise RuntimeError("dtype:{} is not recognized.".format(dtype))
    return value

def safe_clamp(x, min_val, max_val):
    if x.dtype == torch.float16:
        return torch.clamp(x.float(), min_val, max_val).half()
    return torch.clamp(x, min_val, max_val)

def clamp_int(tensor, bit_width=8, is_int=None):
    min_val = -(2 ** (bit_width - 1))
    max_val = 2 ** (bit_width - 1) - 1

    condition1 = is_int is False
    condition2 = is_int is None and torch.min(tensor) >= 0
    if condition1 or condition2:
        min_val = 0
        max_val = 2**bit_width - 1

    out_tensor = safe_clamp(tensor, min_val, max_val)
    out_tensor = out_tensor.to(torch.int64)
    return out_tensor

def compress_weight(weight, bits=8, row=False):
    # Unpack 4-bit values and interpret them as signed integers
    assert bits in [4, 8], "weight only support 4 or 8."
    # 4bit 压缩前需添加offset避免出现负数, 导致 unpack 出问题
    if bits == 4:
        offset = 2 ** (bits - 1) - 1
        weight = weight.clone() + offset
    device = weight.device
    compress_ratio = int(32 / bits)
    weight = weight.to(torch.int32)
    if row:
        if weight.shape[0] % compress_ratio != 0:
            logger.error(f"weight shape[0]={weight.shape[0]} must be multiple of compress_ratio={compress_ratio}")
            sys.exit(-1)
        qweight = torch.zeros((weight.shape[0] // compress_ratio, weight.shape[1]), dtype=torch.int32)
        idx_list = list(range(qweight.shape[0]))
    else:
        if weight.shape[1] % compress_ratio != 0:
            logger.error(f"weight shape[1]={weight.shape[1]} must be multiple of compress_ratio={compress_ratio}")
            sys.exit(-1)
        qweight = torch.zeros((weight.shape[0], weight.shape[1] // compress_ratio), dtype=torch.int32)
        idx_list = list(range(qweight.shape[1]))

    for j in range(0, compress_ratio):
        idx = (np.array(idx_list) * compress_ratio + j).tolist()
        shift_amount = j
        # 动态生成mask，兼容4-bit和8-bit
        mask_val = (2**bits - 1) << (shift_amount * bits)
        mask = torch.tensor(mask_val).to(torch.int32)

        qweight = qweight.to(device)
        mask = mask.to(device)
        # 应用左移操作
        if row:
            qweight[idx_list, :] |= (weight[idx, :] << (shift_amount * bits)) & mask
        else:
            qweight[:, idx_list] |= (weight[:, idx] << (shift_amount * bits)) & mask

    return qweight

# Copied from https://github.com/IST-DASLab/marlin/pull/1
def _unpack_weight(qweight, qzeros, weight_width=4, row=False):
    # Unpack 4-bit values and interpret them as signed integers
    assert weight_width in [4, 8], "weight only support 4 or 8."
    compress_ratio = int(32 / weight_width)
    if row:
        unpacked_shape = (qweight.shape[0] * compress_ratio, qweight.shape[1])
        idx_list = list(range(qweight.shape[0]))
    else:
        unpacked_shape = (qweight.shape[0], qweight.shape[1] * compress_ratio)
        idx_list = list(range(qweight.shape[1]))

    unpacked_weights = torch.zeros(
        unpacked_shape,
        dtype=torch.int8,
        device=qweight.device,
        requires_grad=False,
    )

    unpacked_zeros = torch.zeros(
        (qzeros.shape[0], qzeros.shape[1] * compress_ratio),
        dtype=torch.int8,
        device=qzeros.device,
        requires_grad=False,
    )

    if weight_width == 4:
        mask = 0xF
    elif weight_width == 8:
        mask = 0xFF
    else:
        raise ValueError("weight_width must be 4 or 8")

    for i in range(compress_ratio):
        idx = (np.array(idx_list) * compress_ratio + i).tolist()
        if row:
            unpacked_weights[idx, :] = ((qweight >> (weight_width * i)) & mask).to(torch.int8)
        else:
            unpacked_weights[:, idx] = ((qweight >> (weight_width * i)) & mask).to(torch.int8)

    idx_list = list(range(qzeros.shape[1]))
    for i in range(compress_ratio):
        idx = (np.array(idx_list) * compress_ratio + i).tolist()
        unpacked_zeros[:, idx] = ((qzeros >> (weight_width * i)) & mask).to(torch.int8)

    return unpacked_weights, unpacked_zeros, compress_ratio

# Copied from https://github.com/IST-DASLab/marlin/pull/1
def dequantize_weight(qweight, qzeros, scales, weight_width=4, dtype=torch.float16, row=False):
    is_dtensor = False
    device_mesh = None
    placements = None
    if hasattr(qweight, "to_local"):
        is_dtensor = True
        device_mesh = qweight.device_mesh
        placements = qweight.placements
        qweight = qweight.to_local()
        qweight = qweight.view(torch.int32)

    if hasattr(qzeros, "to_local"):
        qzeros = qzeros.to_local()
        qzeros = qzeros.view(torch.int32)
    if hasattr(scales, "to_local"):
        scales = scales.to_local()

    unpacked_qweight, unpacked_qzeros, compress_ratio = _unpack_weight(qweight, qzeros, weight_width, row)
    group_size = unpacked_qweight.shape[0] // scales.shape[0]
    scales = scales.repeat_interleave(group_size, dim=0)
    unpacked_qzeros = unpacked_qzeros.repeat_interleave(group_size, dim=0)
    unpacked_dqweight = (unpacked_qweight.to(dtype) - unpacked_qzeros.to(dtype)) * scales
    if is_dtensor:
        from torch.distributed.tensor import DTensor

        unpacked_dqweight = DTensor.from_local(unpacked_dqweight, device_mesh=device_mesh, placements=placements)

    return unpacked_dqweight, group_size, compress_ratio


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
            # weight 为3维或者4维代表卷积权重
            if w_dim in [3, 4]:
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
        output = x.to(self.qdtype) / 2**q
        output = clamp_int(torch_round(output), 9, is_int=True)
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


class QLinear2(BaseOperator):
    def __init__(
        self,
        mod,
        input_scale,
        zero_point=None,
        quant_mode="w8a8",
        empty_init=False,
        all_reduce=False,
        tp=1,
        tg=None,
    ):
        super().__init__()
        # 以input_scale的实际划分份数为实际TP数
        if input_scale is not None:
            assert input_scale.dtype == torch.float32, f"input_scale dtype {input_scale.dtype} != torch.float32"
            tp = input_scale.numel()
        self.tp = tp
        self.tg = tg
        dtype = mod.weight.dtype
        device = mod.weight.device
        self.psum_dtype = torch.bfloat16
        self.weight_bit, self.input_bit = self.parse_bit_width(quant_mode)

        # 不管input_scale是0-dim还是1-dim，统一转换成1-dim
        input_scale = torch.tensor(input_scale).view(-1)

        if zero_point is not None:
            zero_point = torch.tensor(zero_point).view(-1)
        self.name = mod.name if hasattr(mod, "name") else mod.__class__.__name__
        self.all_reduce = all_reduce
        weight_scale = getattr(mod, "weight_scale", None)
        self.weight, self.weight_scale = self.quantize_weight_by_channel(
            mod.weight.detach(), tp=self.tp, scale=weight_scale, bit=self.weight_bit
        )
        if self.weight_scale.dim() > 1:
            output_scale = self.weight_scale.to(torch.float32) * input_scale.unsqueeze(1).to(torch.float32).to(device)
        else:
            output_scale = self.weight_scale.to(torch.float32) * input_scale.to(torch.float32).to(device)

        self.input_scale = torch.nn.Parameter((1.0 / input_scale).to(dtype), requires_grad=False)
        self.weight = torch.nn.Parameter(self.weight.to(device).T.contiguous(), requires_grad=False)
        if zero_point is not None:
            self.zero_point = torch.nn.Parameter(zero_point.to(dtype), requires_grad=False)
            self.zp_sum = torch.nn.Parameter(self.get_zp_sum(), requires_grad=False)
        self.output_scale = torch.nn.Parameter(output_scale.to(self.psum_dtype), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(self.weight_scale.to(dtype), requires_grad=False)

        self.output_zp = 0
        self.bias = mod.bias
        if self.bias is not None:
            self.bias = torch.nn.Parameter(self.bias, requires_grad=False)
        self.float_weight = mod.weight

        # print(self.weight.shape[0])
        # print(self.bias)
        # print(self.input_scale)
        # print(self.zero_point)
        # print(self.output_scale)
        # print(self.zp_sum)
        
    def _get_name(self):
        return "QuantizedLinear2"

    def get_weight(self) -> torch.Tensor:
        if self.weight_scale.dim() > 1:
            weight = self.weight * self.weight_scale.transpose(0, 1)
        else:
            weight = self.weight * self.weight_scale.unsqueeze(0)
        return weight

    def polish(self):
        keep_names = ["float_weight", "float_bias"]
        for name in list(dict(self.named_parameters()).keys()):
            if name in keep_names and not self.disable_quant:
                delattr(self, name)

    def get_zp_sum(self):
        input_shape = [1, self.weight.shape[0]]
        device = self.weight.device
        input = torch.ones(input_shape).to(self.qdtype).to(device) * self.zero_point[0].to(device)
        zp_sum = torch.matmul(input.to(self.qdtype), self.weight.to(self.qdtype)).to(self.psum_dtype)
        return zp_sum.squeeze(0)

    def forward(self, x):
        return torch.ops.rpu.linear_w8a8(
            x,
            self.weight,
            self.input_scale,
            self.output_scale) # option : zero_point / zp_sum / bias

class QLinear4(BaseOperator):
    def __init__(
        self,
        mod=None,
        node_name=None,
        wq_params=None,
        wq_mode="RTN",
        weight_width=8,
        dtype=torch.bfloat16,
        reserve_float_weight=False,
        prefix="",
        compress_type="TX8",
        group_size=128,
        all_reduce=False,
        tp=1,
        tg=None,
    ):
        super().__init__()
        if mod:  # else create an empty container
            self.bias = mod.bias
            self.fdtype = dtype
            self.wq_mode = wq_mode
            self.weight_width = weight_width
            self.name = node_name
            self.all_reduce = all_reduce
            self.row = compress_type != "TX8"

            group_size, compress_ratio, weight = self.rtn_quant(
                mod.weight, group_size=group_size, bits=weight_width, reserve_float_weight=reserve_float_weight
            )
            
            self.tp = tp
            self.tg = tg
            self.group_size = group_size
            self.compress_ratio = compress_ratio

    def _get_name(self):
        return "QuantizedLinear4"

    def polish(self):
        polish_params = ["weight"]
        for name in list(dict(self.named_parameters()).keys()):
            if name in polish_params:
                delattr(self, name)
                print(f"QLinear4 polish {self.name}.{name}")

    def get_weight(self):
        if hasattr(self, "weight"):
            return self.weight
        if not hasattr(self.qweight, "to_local"):
            assert self.qweight.dtype == torch.int32

        if self.qweight.dim() == 4:
            # [n, c, cin, cout/cr] -> [cin, cout / cr] -> [cin, cout]
            n, channel, cin, _ = self.qweight.shape
            weight, _, _ = dequantize_weight(
                self.qweight.reshape(-1, self.qweight.size(-1)),
                self.qzeros.reshape(-1, self.qzeros.size(-1)),
                self.scales.reshape(-1, self.scales.size(-1)),
                self.weight_width,
                dtype=self.fdtype,
                row=self.row,
            )
            # [cin, cout] -> [n, c, cin, cout]
            weight = weight.reshape(n, channel, cin, -1)
        else:
            weight, _, _ = dequantize_weight(
                self.qweight, self.qzeros, self.scales, self.weight_width, dtype=self.fdtype, row=self.row
            )
        return weight

    def forward(self, x):
        return torch.ops.rpu.linear_w8a16(
            x,
            self.qweight,
            self.qzeros,
            self.scales)

    def rtn_quant(self, ori_weight, group_size=128, bits=8, sym=True, reserve_float_weight=False):
        weight = ori_weight.detach().clone()
        original_shape = weight.shape
        n, c = None, None
        if weight.dim() == 4:
            n, c, cin, cout = weight.shape  # [n, c, cin, cout/cr]
            weight = weight.reshape(-1, cout).T  # [cin, cout] -> [cout, cin]

        cout, cin = weight.shape
        q_max = 2 ** (bits - 1) - 1
        q_min = -q_max
        compress_ratio = 32 // bits
        # print(cin)
        # print(cout)
        assert cin % group_size == 0
        weight = weight.reshape((cout, int(cin / group_size), group_size))
        weight_max = weight.max(2)[0][:, :]
        weight_min = weight.min(2)[0][:, :]

        tmp = (weight_min == 0) & (weight_max == 0)
        weight_min[tmp] = -1
        weight_max[tmp] = +1

        if sym:
            weight_max = weight.abs().max(2)[0][:, :]
            scales = weight_max.to(torch.float32) / q_max
            qzeros = torch.zeros_like(scales)
        else:
            scales = (weight_max - weight_min).to(torch.float32) / (q_max - q_min)
            qzeros = torch.round(-weight_min / scales) + q_min

        scales = scales.unsqueeze(-1)
        qzeros = qzeros.unsqueeze(-1).to(torch.int32)
        scale_zeros = qzeros * scales

        idx = list(range(int(cin / group_size)))
        intweight = torch.round(((weight[:, idx] + scale_zeros[:, idx]) / scales[:, idx]).float()).to(torch.int)
        intweight = intweight.reshape([cout, cin])
        scales = scales.squeeze(-1).t()
        intweight = intweight.t()
        qzeros = qzeros.squeeze(-1).t()
        pack_qweight = compress_weight(intweight, bits, row=self.row)
        pack_qzeros = compress_weight(qzeros, bits)

        self.qweight = torch.nn.Parameter(pack_qweight.to(torch.int32).contiguous(), requires_grad=False)
        self.qzeros = torch.nn.Parameter(pack_qzeros.to(torch.int32).contiguous(), requires_grad=False)
        self.scales = torch.nn.Parameter(scales.to(self.fdtype).contiguous(), requires_grad=False)

        if len(original_shape) == 4:
            # [n * c * cin, cout/cr] -> [n, c, cin, cout/cr]
            self.qweight.data = self.qweight.data.reshape(n, c, -1, self.qweight.shape[-1])
            self.qzeros.data = self.qzeros.data.reshape(n, c, -1, self.qzeros.shape[-1])
            self.scales.data = self.scales.data.reshape(n, c, -1, self.scales.shape[-1])

        if reserve_float_weight:
            weight, _, _ = dequantize_weight(self.qweight, self.qzeros, self.scales, bits, self.fdtype, row=self.row)
            self.weight = torch.nn.Parameter(
                weight.to(self.fdtype).to(ori_weight.device).contiguous(), requires_grad=False
            )
        return group_size, compress_ratio, ori_weight

    @property
    def out_feature(self):
        if len(self.qweight.shape) == 4:
            return self.qweight.shape[3] * self.compress_ratio
        return self.qweight.shape[1] * self.compress_ratio

    @property
    def in_feature(self):
        if len(self.qweight.shape) == 4:
            return self.qweight.shape[2]
        return self.qweight.shape[0]

def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)

def export_in_subprocess(model_trace, tp=1):
    try:
        module = fx.export_and_import(
            prog,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True
        )

        print(module)
        export_bc_file(module, "test_quant/test_quant.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)

def bfloat16_to_bytes(tensor):
    import ctypes
    tensor = tensor.contiguous()
    storage = tensor.storage()
    ptr = storage.data_ptr()
    num_elements = storage.size()
    element_size = 2
    byte_data = (ctypes.c_ubyte * (num_elements * element_size)).from_address(ptr)
    return np.array(byte_data).tobytes()


if __name__ == "__main__":
    args = sys.argv[1:]
    command = "0"
    if not args:
        print("未提供参数，请输入使用 '2或者4'，分别代表qlinear2或qlinear4。")
    else:
        command = args[0].lower()
    device = "cpu"
    x = torch.randn((1, 4, 128), device=device, dtype=torch.bfloat16)
    if command == "2":
        float_linear1 = nn.Linear(128, 32, bias=False, device=device, dtype=torch.bfloat16) # 需要带bias的话就去掉 bias=False
        input_scale = torch.tensor([0.8])

        qlinear2 = QLinear2(float_linear1, input_scale)
        out_tensor = qlinear2.forward(x)
        print(out_tensor.shape)

        os.makedirs('test_quant', exist_ok=True)
        os.makedirs('test_quant/ref_data', exist_ok=True)

        # np.array(x).tofile("test_quant/ref_data/in0.bin")
        with open(f"test_quant/ref_data/in0.bin", "wb") as f:
            f.write(bfloat16_to_bytes(x))
        # np.array(out_tensor).tofile("test_quant/ref_data/out0_ref.bin")
        with open(f"test_quant/ref_data/out0_ref.bin", "wb") as f:
            f.write(bfloat16_to_bytes(out_tensor))
        traced = symbolic_trace(qlinear2)
        prog = torch.export.export(traced,
                            args=(x, ),
                            strict=False)
        print("=" * 20 + "exported_program" + "=" * 20)
        # print(prog)
        export_in_subprocess(prog)
    elif command == "4":
        float_linear = nn.Linear(128, 16, bias=False, device=device, dtype=torch.bfloat16)
        qlinear4 = QLinear4(float_linear, wq_mode="RTN", weight_width=8)
        out_tensor = qlinear4.forward(x)
        print(out_tensor.shape)

        os.makedirs('test_quant', exist_ok=True)
        os.makedirs('test_quant/ref_data', exist_ok=True)

        # np.array(x).tofile("test_quant/ref_data/in0.bin")
        with open(f"test_quant/ref_data/in0.bin", "wb") as f:
            f.write(bfloat16_to_bytes(x))
        # np.array(out_tensor).tofile("test_quant/ref_data/out0_ref.bin")
        with open(f"test_quant/ref_data/out0_ref.bin", "wb") as f:
            f.write(bfloat16_to_bytes(out_tensor))
        traced = symbolic_trace(qlinear4)
        prog = torch.export.export(traced,
                            args=(x, ),
                            strict=False)
        print("=" * 20 + "exported_program" + "=" * 20)
        print(prog)
        export_in_subprocess(prog)