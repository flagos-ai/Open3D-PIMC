import torch
from torch import nn
from torch.fx import symbolic_trace
import numpy as np
import os
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType

class TestAdd(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputTensor1, inputTensor2) -> torch.Tensor:
        output = torch.add(inputTensor1, inputTensor2)
        return output

if __name__ == "__main__":
    input_tensor1 = torch.randn((1, 2, 16), dtype=torch.float16)
    input_tensor2 = torch.randn((1, 2, 16), dtype=torch.float16)
    Add = TestAdd().eval()
    output_tensor = Add.forward(input_tensor1, input_tensor2)
    
    print(input_tensor1)
    print(input_tensor2)
    print(output_tensor)

    os.makedirs('test_add', exist_ok=True)
    os.makedirs('test_add/ref_data', exist_ok=True)

    np.array(input_tensor1).tofile("test_add/ref_data/in1.bin")
    np.array(input_tensor2).tofile("test_add/ref_data/in2.bin")
    np.array(output_tensor).tofile("test_add/ref_data/out0_ref.bin")
    
    traced = symbolic_trace(Add)

    prog = torch.export.export(
        traced, 
        (input_tensor1, input_tensor2), 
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

    export_bc_file(module, "test_add/test_add.mlir")
