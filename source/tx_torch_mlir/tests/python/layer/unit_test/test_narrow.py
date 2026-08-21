import operator
import re
import sympy
import math
from types import NoneType
from dataclasses import dataclass
from types import BuiltinMethodType, BuiltinFunctionType
import torch
from torch import nn
import torch.fx as torch_fx
from torch.fx.passes.shape_prop import TensorMetadata
from torch import (
    dtype as TorchDtype,
    FunctionSchema,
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

class TestNarrow(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input_, start, sequence_length, stride) -> torch.Tensor:
        # axis = torch.tensor(2, dtype=torch.int32)
        # start = torch.tensor(0, dtype=torch.int32)
        output = torch.ops.rpu.narrow_op(input_, dim=2, start=start, length=sequence_length, stride=stride)
        return output

if __name__ == "__main__":
    narrow = TestNarrow()
    input_0 = torch.randn((1, 32, 128), dtype=torch.float16)

    input_1 = torch.zeros((1), dtype=torch.int64)  # start 入参 = 0
    
    input_2 = torch.ones((1), dtype=torch.int64) * 64

    input_3 = torch.ones((1), dtype=torch.int64)   # stride 入参 = 1

    output_tensor = narrow.forward(input_0, input_1, input_2, input_3)
    
    #print(input_)
    print(output_tensor.shape)
    os.makedirs('test_narrow', exist_ok=True)
    os.makedirs('test_narrow/ref_data', exist_ok=True)
    np.array(input_0).tofile("test_narrow/ref_data/in0.bin")
    np.array(input_1).tofile("test_narrow/ref_data/in1.bin")
    np.array(output_tensor).tofile("test_narrow/ref_data/out0_ref.bin")
    prog = torch.export.export(
        narrow, 
        (input_0, input_1, input_2, input_3), 
        strict=False
    )
    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)
    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    def export_bc_file(module, filename):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)

    export_bc_file(module, "test_narrow/test_narrow.mlir")


# cp -r /data/liuxiao/inference/tx_torch_mlir/tests/python/layer/unit_test/test_narrow /data/liuxiao/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference20260325
# run_model_test torch inference20260325 test_narrow --option=\"--codegen_path=test_narrow--debug_mode=1\" > ci_2_sglang.log 2>&1