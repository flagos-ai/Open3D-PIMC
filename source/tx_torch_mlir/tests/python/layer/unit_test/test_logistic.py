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
import torch.nn.functional as F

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


class TestRMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6):
        super().__init__()
        self.create_weights(self, hidden_size, torch.float16)
        self.variance_epsilon = eps

    def create_weights(self,
                       layer: torch.nn.Module,
                       hidden_size: int,
                       params_dtype: torch.dtype):
        self.weight = Parameter(torch.ones(hidden_size, dtype=params_dtype),
                                requires_grad=False)
        layer.register_parameter("weight", self.weight)
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        output = torch.ops.rpu.rms_norm_op(input_, self.weight, self.variance_epsilon)

        return output

    
class TxQwen3logistic(nn.Module):

    def __init__(
        self,
        head_size: int,
        seq_len: int,
        last_index_tensor : torch.Tensor,
    ) -> None:
        super().__init__()
        self.hidden_size = head_size
        self.seq_len = seq_len
        self.vocab_size = 151936
        self.axis = 1
        self.extend_seq_lens = 1
        self.last_index_tensor = last_index_tensor
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        self.lm_head.weight.data = self.lm_head.weight.data.half() # lm_head的权重类型默认是f32，这里强转成f16，可能有问题
        self.norm = TestRMSNorm(self.hidden_size, eps = 1e-6)
        self.output_softmax = nn.Softmax(dim=1)
        # last_index = torch.cumsum(self.extend_seq_lens, dim=0) - 1

    def forward(
            self,
            hidden_states: torch.Tensor,
            ) -> torch.Tensor:

        hidden_states = self.norm(hidden_states)
        pruned_states = torch.ops.rpu.gather_cache_op(hidden_states, self.last_index_tensor, self.axis)
        logits = self.lm_head(pruned_states)
        output = self.output_softmax(logits)
        return logits
    
def gen_tx_ir(op_module, head_num, seq_len, head_dim):
    traced = symbolic_trace(op_module)

    prog = torch.export.export(
        traced, 
        (torch.randn([head_num, seq_len, head_dim], dtype=torch.float16), ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    # print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=False,
        verbose=False,
    )

    # print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_logistic/test_logistic.mlir")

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
    head_num = 1 # 此处特指 batch
    head_dim = 4096
    seq_len = 17
    
    input_tensor = torch.randn((head_num, seq_len, head_dim), dtype=torch.float16)
    last_index = [5]
    last_index_tensor = torch.randint(0, seq_len, last_index)
    print(last_index_tensor)
    logistic = TxQwen3logistic(head_dim, seq_len, last_index_tensor).eval()
    output_tensor = logistic.forward(input_tensor)

    print(input_tensor)
    print(output_tensor)
    os.makedirs('test_logistic', exist_ok=True)
    os.makedirs('test_logistic/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_logistic/ref_data/in1.bin")
    np.array(last_index_tensor).tofile("test_logistic/ref_data/in0.bin")
    # print(output_tensor.dtype)
    np.array(output_tensor).tofile("test_logistic/ref_data/out0_ref.bin")
    
    gen_tx_ir(logistic, head_num, seq_len, head_dim)

    # cmodel vaild example
    # cp -r test_mlp/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_mlp --option=\"--codegen_path=test_mlp--debug_mode=1\" > ci_2_sglang.log 2>&1
