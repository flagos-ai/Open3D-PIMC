from dataclasses import dataclass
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
import torch
from torch import nn
from torch.fx import symbolic_trace

import numpy as np
import os
from torch_mlir import fx

from torch_mlir.compiler_utils import (
    OutputType,
)
import torch_mlir.layer.tx_ops


class TestHcPost(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        return torch.ops.rpu.hc_post_op(x, residual, post, comb)


def export_bc_file(module, filename):
    binary_data = module.operation.get_asm(binary=True)
    try:
        with open(filename, "wb") as f:
            f.write(binary_data)
    except Exception as e:
        print(f"失败：{e}，错误码：{getattr(e, 'errno', -1)}")


def export_in_subprocess(model_trace, tp, output_file):
    tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (2, 8)}
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TORCH,
            enable_ir_printing=True,
            verbose=False,
            tensor_parallel=tp,
            chip_mesh=tp_mesh[tp],
        )
        export_bc_file(module, output_file)
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)


def save_tensor_to_bin(
    tensor: torch.Tensor, name: str, dtype: torch.dtype = torch.bfloat16
):
    t = tensor.to(dtype)
    if t.dtype != torch.bfloat16:
        t.detach().cpu().numpy().tofile(f"{name}.bin")
    else:
        with open(f"{name}.bin", "wb") as f:
            f.write(t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes())


if __name__ == "__main__":

    batch_size = 1
    seq_len = 64
    hidden = 4096
    hc_mult = 4
    dtype = torch.float32

    x = torch.randn((batch_size, seq_len, hidden), dtype=dtype)
    residual = torch.randn((batch_size, seq_len, hidden), dtype=dtype)
    post = torch.randn((batch_size, seq_len, hc_mult), dtype=dtype)
    comb = torch.randn((batch_size, seq_len, hc_mult, hc_mult), dtype=dtype)

    if batch_size == 1:
        root_dir = "/qw-tcdata/zhangzhao/temp/test_hc_post/"

    os.makedirs(root_dir, exist_ok=True)
    os.makedirs(f"{root_dir}/ref_data", exist_ok=True)

    input_list = [
        x,
        residual,
        post,
        comb,
    ]

    # for i, item in enumerate(input_list):
    #     print(f"input{i}, shape: {item.shape}")
    #     save_tensor_to_bin(item, f"{root_dir}/ref_data/in{i}")

    hc_post = TestHcPost().eval()
    output = hc_post.forward(x, residual, post, comb)

    # output_list = [output]

    # for i, item in enumerate(output_list):
    #     print(f"output{i}, shape: {item.shape}")
    #     save_tensor_to_bin(item, f"{root_dir}/ref_data/out{i}_ref")

    prog = torch.export.export(hc_post, tuple(input_list), strict=False)

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    export_in_subprocess(prog, 1, f"{root_dir}/test_hc_post.mlir")

    # cmodel vaild example
    # cp -r /qw-tcdata/zhangzhao/temp/test_hc_post/ /login_home/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_hc_post --option=\"--codegen_path=test_hc_post--chip_num=1,1--debug_mode=1\" > ci_2_sglang.log 2>&1
