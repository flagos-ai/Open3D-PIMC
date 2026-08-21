import torch
from torch import nn
from torch.fx import symbolic_trace
import numpy as np
import os
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType

def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)

def export_in_subprocess(model_trace):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )
        export_bc_file(module, "test_argsort/test_argsort.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)

class TestArgmax(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, input_tensor) -> torch.Tensor:

        output = torch.argmax(input_tensor, dim=1)
        return output

if __name__ == "__main__":
    input_tensor = torch.randn((2,3), dtype=torch.float16)
    model = TestArgmax().eval()
    output_tensor = model.forward(input_tensor)
    
    print(input_tensor)
    print(output_tensor)

    os.makedirs('test_argmax', exist_ok=True)
    os.makedirs('test_argmax/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_argmax/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_argmax/ref_data/out0_ref.bin")
    
    prog = torch.export.export(
        model, 
        (input_tensor, ), 
        strict=True
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    export_in_subprocess(prog)

    # cmodel vaild example
    # cp -r test_argmax/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_argmax --option=\"--codegen_path=test_argmax--debug_mode=1\" > ci_2_sglang.log 2>&1
