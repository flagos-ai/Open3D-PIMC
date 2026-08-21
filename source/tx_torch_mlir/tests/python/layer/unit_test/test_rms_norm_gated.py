
import numpy as np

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

import torch.nn.functional as F
import numpy as np
import os

from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm as GemmaRMSNorm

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

import argparse

class TestRMSNormGated(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6):
        super().__init__()
        self.create_weights(self, hidden_size, torch.float16)
        self.variance_epsilon = eps
        # self.m = torch.nn.SiLU()

    def create_weights(self,
                       layer: torch.nn.Module,
                       hidden_size: int,
                       params_dtype: torch.dtype):
        
        self.weight = Parameter(torch.rand(hidden_size, dtype=params_dtype),
                                requires_grad=False)
        layer.register_parameter("weight", self.weight)

    def forward(self, input_, gate) -> torch.Tensor:
        input_dtype = input_.dtype
        output = torch.ops.rpu.rms_norm_op(input_, self.weight, self.variance_epsilon)
        output = output * F.silu(gate.to(torch.float32))
        return output.to(input_dtype)

def load_npy_as_tensor(path: str) -> torch.Tensor:
    if path is None or path == "" :
        return None
    arr = np.load(path, allow_pickle=False)
    t = torch.from_numpy(arr)
    print(f"load weight of {path} shape is : {t.shape}")

    # 如果之前 BF16 是按 uint16 存的，按位还原
    if t.dtype == torch.uint16:
        t = t.view(torch.bfloat16)

    return t

def compare_two_tensor(A: torch.tensor, B: torch.tensor, to_float32: bool = True):
    if A.shape != B.shape:
        print(f"[Warning] Shape mismatch: {A.shape} vs {B.shape}")
        return

    if to_float32:
        A = A.float()
        B = B.float()

    diff = A - B

    mse = torch.mean(diff * diff).item()
    mae = torch.mean(diff.abs()).item()
    l2 = torch.norm(diff).item()
    max_abs = diff.abs().max().item()
    cos = F.cosine_similarity(A.flatten(), B.flatten(), dim=0).item()

    print("========== Compare Result ==========")
    print(f"Shape  : {tuple(A.shape)}")
    print(f"MSE    : {mse}")
    print(f"MAE    : {mae}")
    print(f"L2     : {l2}")
    print(f"MaxAbs : {max_abs}")
    print(f"Cosine : {cos}")
    print("====================================")


if __name__ == "__main__":
    
    head_dim = 128
    seq_len = 40
    eps = 1e-6
    input_tensor = torch.randn((seq_len, head_dim), dtype=torch.float16)
    gate_tensor = torch.randn((seq_len, head_dim), dtype=torch.float16)

    rms_norm_gated = TestRMSNormGated(head_dim, eps).eval()
    output_tensor = rms_norm_gated.forward(input_tensor, gate_tensor)


    os.makedirs('test_rms_norm_gated', exist_ok=True)
    os.makedirs('test_rms_norm_gated/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_rms_norm_gated/ref_data/in0.bin")
    np.array(gate_tensor).tofile("test_rms_norm_gated/ref_data/in1.bin")
    np.array(output_tensor).tofile("test_rms_norm_gated/ref_data/out0_ref.bin")

    traced = symbolic_trace(rms_norm_gated)
    
    prog = torch.export.export(
        traced, 
        (torch.randn([seq_len, head_dim], dtype=torch.float16), torch.randn([seq_len, head_dim], dtype=torch.float16),), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(f"prog : {prog}" )

    def export_in_subprocess(prog):
        module = fx.export_and_import(
            prog,
            # output_type=OutputType.TORCH,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )

        print(f"module : {module}")

        def export_bc_file(module, filename):

            binary_data = module.operation.get_asm(binary=True)

            with open(filename, "wb") as f:
                f.write(binary_data)

        export_bc_file(module, "test_rms_norm_gated/test_rms_norm_gated.mlir")

    export_in_subprocess(prog)
    # cmodel vaild example
    # cp -r test_rms_norm_gated/ /login_home/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_rms_norm_gated --option=\"--codegen_path=test_rms_norm_gated--debug_mode=1\" > ci_2_sglang.log 2>&1
