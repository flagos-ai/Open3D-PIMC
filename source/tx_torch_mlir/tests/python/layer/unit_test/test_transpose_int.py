
from dataclasses import dataclass

import torch
from torch import nn
from torch.fx import symbolic_trace

import numpy as np
import os
from torch_mlir import fx

from torch_mlir.compiler_utils import (
    OutputType,
)

class TestTransposeInt(nn.Module):
    def __init__(
        self,
        dim0: int,
        dim1: int
    ):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, 
                input_: torch.Tensor, 
                ) -> torch.Tensor:
        output = torch.transpose(input_, self.dim0, self.dim1)
        return output

def export_in_subprocess(model_trace, queue):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )
        export_bc_file(module, "test_transpose_int/test_transpose_int.mlir")
        queue.put("success")
    except Exception as e:
        queue.put(("error", str(e)))

def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)

if __name__ == "__main__":

    head_dim = 128
    head_num = 32
    seq_len = 409

    input_tensor = torch.randn((seq_len, head_num * head_dim), dtype=torch.float16)
    transpose_int = TestTransposeInt(0, 1).eval()
    output_tensor = transpose_int.forward(input_tensor)

    # print(input_tensor)
    # print(output_tensor)

    os.makedirs('test_transpose_int', exist_ok=True)
    os.makedirs('test_transpose_int/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_transpose_int/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_transpose_int/ref_data/out0_ref.bin")

    prog = torch.export.export(
        transpose_int, 
        (torch.randn([seq_len, head_num * head_dim], dtype=torch.float16),), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        # output_type=OutputType.TORCH,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    print(module)

    def export_bc_file(module, filename):

        binary_data = module.operation.get_asm(binary=True)

        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_transpose_int/test_transpose_int.mlir")

    # cmodel vaild example
    # cp -r test_transpose_head/ /login_home/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_transpose_head --option=\"--codegen_path=test_transpose_head--debug_mode=1\" > ci_2_sglang.log 2>&1
