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
from transformers import AutoConfig
from torch_mlir.model.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

def export_in_subprocess(model_trace, tp):
    tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (4, 2), 16: (2, 8)}
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TORCH,
            # output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
            tensor_parallel=tp,
            chip_mesh=tp_mesh[tp]
        )
        # export_bc_file(module, f"/qw-tcdata/zhangzhao/temp/test_qwen3/test_qwen3.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)

if __name__ == "__main__":

    model_path = "/nvme4/chenhao1/Qwen2.5-VL-7B-Instruct"
    config = AutoConfig.from_pretrained(model_path)

    config.vision_config.depth = 1
    config.pretraining_tp = 2
    config.vision_config.pretraining_tp = 2
    num_heads = config.vision_config.num_heads
    hidden_size = config.vision_config.hidden_size

    visual = Qwen2_5_VisionTransformerPretrainedModel._from_config(config.vision_config).eval().to(torch.bfloat16)
    
    for i, block in enumerate(visual.blocks):
        block.attn.qkv.weight.data = block.attn.qkv.weight.data.reshape(3, num_heads, -1, hidden_size).permute(1, 0, 2, 3).reshape(-1, hidden_size)
        block.attn.qkv.bias.data = block.attn.qkv.bias.data.reshape(3, num_heads, -1).permute(1, 0, 2).reshape(-1,)

    # print(visual.blocks[0].attn.qkv.weight.data.shape)
    # print(visual.blocks[0].attn.qkv.bias.data.shape)
    input_tensor = torch.randn((10764, 1176), dtype=torch.bfloat16)
    rotary_pos_emb = torch.randn((10764, 40), dtype=torch.bfloat16)
    image_grid_thw = torch.tensor([[1,  78, 138]], dtype=torch.int32)
    # model = Qwen2_5_VisionPatchEmbed().eval().to(torch.bfloat16)
    # output_tensor = model.forward(input_tensor)

    prog = torch.export.export(
        visual, 
        (input_tensor, image_grid_thw, rotary_pos_emb), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    # print(prog)

    export_in_subprocess(prog, config.vision_config.pretraining_tp)

