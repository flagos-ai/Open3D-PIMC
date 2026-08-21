import os
import dataclasses
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

import torch_mlir.layer.tx_ops

import numpy as np
import os
from torch_mlir import fx
import torch.fx as torch_fx
from torch.fx import GraphModule, symbolic_trace
from torch.fx.passes.shape_prop import TensorMetadata
from torch.export.graph_signature import InputSpec as TypingInputSpec
from torch import (
    dtype as TorchDtype,
    FunctionSchema,
)

from torch_mlir.compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
)


class TestReduceScatterAllGather(nn.Module):
    """对应 TestAllReduce,但把 reduce_sum_op(all-reduce)拆成
    reduce_scatter_op + all_gather_op 两步,验证两个原语的组合。
    """

    def __init__(self, input_size: int, output_size: int, tp_size: int):
        super().__init__()
        self.create_weights(self, input_size, output_size, torch.float16)
        self.tp = tp_size
        self.output_size = output_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
    ):

        self.weight = Parameter(
            torch.randn(output_size, input_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("weight", self.weight)

        self.bias = None

    def forward(self, input_) -> torch.Tensor:

        slice = self.output_size // self.tp
        proj_slices = torch.ops.rpu.split_op(self.weight, slice, dim=0)

        out_proj = [F.linear(input_, proj_slices[i]) for i in range(self.tp)]

        # reduce_sum_op 的等价拆解: 先 reduce_scatter (stack 所有 shard 成单 tensor),
        # 再 all_gather 拼回全量
        reduced = torch.ops.rpu.reduce_scatter_op(out_proj, self.tp, dim=0)

        partials = [torch.nn.functional.silu(reduced[i]) for i in range(self.tp)]

        output = torch.ops.rpu.all_gather_op(partials, 0)
        return output


def export_in_subprocess(model_trace, tp):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TORCH,
            enable_ir_printing=True,
            verbose=True,
            tensor_parallel=tp,
            chip_mesh=(1, tp),
        )
        export_bc_file(module, "test_rs_ag/test_rs_ag.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)


def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)


import multiprocessing

if __name__ == "__main__":

    tp = 2
    input_tensor = torch.randn((2, 32), dtype=torch.float16)
    model = TestReduceScatterAllGather(32, 16, tp).eval()
    output_tensor = model.forward(input_tensor)

    print(input_tensor)
    print(output_tensor)

    os.makedirs("test_rs_ag", exist_ok=True)
    os.makedirs("test_rs_ag/ref_data", exist_ok=True)

    os.makedirs("test_rs_ag/ref_data/chip0", exist_ok=True)
    os.makedirs("test_rs_ag/ref_data/chip1", exist_ok=True)

    np.array(input_tensor).tofile("test_rs_ag/ref_data/chip0/in0.bin")
    np.array(output_tensor).tofile("test_rs_ag/ref_data/chip0/out0_ref.bin")

    np.array(input_tensor).tofile("test_rs_ag/ref_data/chip1/in0.bin")
    np.array(output_tensor).tofile("test_rs_ag/ref_data/chip1/out0_ref.bin")

    traced = symbolic_trace(model)

    prog = torch.export.export(
        traced, (torch.randn([2, 32], dtype=torch.float16),), strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    export_in_subprocess(prog, tp)

    # cmodel vaild example
    # cp -r test_rs_ag/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_rs_ag --option=\"--codegen_path=test_rs_ag--debug_mode=1--chip_num=1,2\" > ci_2_sglang.log 2>&1
