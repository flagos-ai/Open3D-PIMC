from typing import (
    Optional,
    Tuple,
    Union,
)

import torch
from torch import nn
from torch.fx import symbolic_trace
import numpy as np
import os
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType,

class TestSqueezeDim(nn.Module):
    def __init__(self, dim: Optional[Union[int, Tuple[int,...]]] = None):
        super().__init__()
        self.dim = dim

    def forward(self, input_) -> torch.Tensor:
        output = torch.squeeze(input_, dim=self.dim)
        return output

if __name__ == "__main__":
    input_tensor = torch.randn((2, 1, 3), dtype=torch.float16)
    squeezeDim = TestSqueezeDim(dim=1).eval()
    output_tensor = squeezeDim.forward(input_tensor)
    
    print(input_tensor)
    print(output_tensor)

    os.makedirs('test_squeeze_dim', exist_ok=True)
    os.makedirs('test_squeeze_dim/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_squeeze_dim/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_squeeze_dim/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(squeezeDim)

    prog = torch.export.export(
        traced, 
        (input_tensor,), 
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

    export_bc_file(module, "test_squeeze_dim/test_squeeze_dim.mlir")

