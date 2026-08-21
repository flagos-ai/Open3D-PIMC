from torch_mlir.model.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import torch

import torch.fx as torch_fx
from torch.fx import GraphModule, symbolic_trace
from torch.fx.passes.shape_prop import TensorMetadata
from torch.export.graph_signature import InputSpec as TypingInputSpec
from torch import (
    dtype as TorchDtype,
    FunctionSchema,
)
from torch import nn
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

from torch_mlir.model.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

def bfloat16_to_bytes(tensor):
    import ctypes
    tensor = tensor.contiguous()
    storage = tensor.storage()
    ptr = storage.data_ptr()
    num_elements = storage.size()
    element_size = 2
    byte_data = (ctypes.c_ubyte * (num_elements * element_size)).from_address(ptr)
    return np.array(byte_data).tobytes()

def export_bc_file(module, filename):
    binary_data = module.operation.get_asm(binary=True)
    with open(filename, "wb") as f:
        f.write(binary_data)

def export_in_subprocess(model_trace, tp, output_file):
    tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (2, 8)}
    try:
        module = fx.export_and_import(
            model_trace,
            # output_type=OutputType.TORCH,
            output_type=OutputType.TX8BE,
            enable_ir_printing=False,
            verbose=False,
            tensor_parallel=tp,
            chip_mesh=tp_mesh[tp]
        )
        export_bc_file(module, output_file)
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)

if __name__ == "__main__":

    model_path = "/nvme4/chenhao1/Qwen3.5-35B-A3B-Base"

    config = AutoConfig.from_pretrained(model_path)

    tp_size = config.text_config.pretraining_tp
    # config.text_config.num_hidden_layers = 1

    model = Qwen3_5MoeForCausalLM(config.text_config).from_pretrained(model_path, dtype=torch.bfloat16)

    # model = Qwen3_5MoeSparseMoeBlock(config.text_config).to(torch.bfloat16)

    # model = SliceExperts().to(torch.float16)

    max_ctx_len = 512
    hidden_size = 2048

    in0 = torch.randn([1, max_ctx_len, hidden_size], dtype=torch.bfloat16)     # hidden_size

    #out0 = model.forward(in0)
    out0 = model.model.layers[0].mlp.forward(in0)

    print(out0.shape)

    os.makedirs('test_moe', exist_ok=True)
    os.makedirs('test_moe/ref_data', exist_ok=True)

    for i in range(tp_size):
        os.makedirs("test_moe/ref_data/chip{}".format(i), exist_ok=True)

        with open("test_moe/ref_data/chip{}/in0.bin".format(i), "wb") as f:
            f.write(bfloat16_to_bytes(in0))

        with open("test_moe/ref_data/chip{}/out0_ref.bin".format(i), "wb") as f:
            f.write(bfloat16_to_bytes(out0))


    prog = torch.export.export(
        model.model.layers[0].mlp, 
        (in0, ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    # print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TORCH,
        enable_ir_printing=False,
        verbose=False,
    )

    export_in_subprocess(prog, tp_size, "test_moe/test_moe.mlir")

    # cmodel vaild example
    # cp -r test_moe/ ./toolchain/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_moe --option=\"--codegen_path=test_moe--debug_mode=1--chip_num=2,4\" > ci_2_sglang.log 2>&1