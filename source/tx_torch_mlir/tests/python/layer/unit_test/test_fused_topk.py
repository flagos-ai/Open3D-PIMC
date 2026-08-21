import torch
from torch import nn
from torch.fx import symbolic_trace
import numpy as np
import os
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType
import torch_mlir.layer.tx_ops

def bfloat16_to_bytes(tensor):
    import ctypes
    tensor = tensor.contiguous()
    storage = tensor.storage()
    ptr = storage.data_ptr()
    num_elements = storage.size()
    element_size = 2
    byte_data = (ctypes.c_ubyte * (num_elements * element_size)).from_address(ptr)
    return np.array(byte_data).tobytes()

class TestFusedTopk(nn.Module):
    def __init__(self):
        super().__init__()
        self.top_k = 8

    def forward(self, router_logits):
        router_scores, router_indices = torch.ops.rpu.fused_topk_op(router_logits, self.top_k)
        return router_scores, router_indices


if __name__ == "__main__":
    input_tensor0 = torch.randn((1, 128, 256), dtype=torch.float16)
    input_tensor0 = torch.nn.functional.softmax(input_tensor0, dim=-1)

    topk = TestFusedTopk().eval()
    router_scores, router_indices = topk.forward(input_tensor0)

    os.makedirs('test_ftopk', exist_ok=True)
    os.makedirs('test_ftopk/ref_data', exist_ok=True)

    # with open(f"test_ftopk/ref_data/in0.bin", "wb") as f:
    #     f.write(bfloat16_to_bytes(input_tensor0))

    # with open(f"test_ftopk/ref_data/out0_ref.bin", "wb") as f:
    #     f.write(bfloat16_to_bytes(router_scores))

    input_tensor0.numpy().tofile("test_ftopk/ref_data/in0.bin")
    router_scores.numpy().tofile("test_ftopk/ref_data/out0_ref.bin")
    router_indices.numpy().tofile("test_ftopk/ref_data/out1_ref.bin")

    prog = torch.export.export(
        topk, 
        (input_tensor0, ), 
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

    export_bc_file(module, "test_ftopk/test_ftopk.mlir")

    # cmodel vaild example
    # cp -r test_ftopk/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_ftopk --option=\"--codegen_path=test_ftopk--debug_mode=1\" > ci_2_sglang.log 2>&1

