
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

class TestHcSplitSinkHorn(nn.Module):
    def __init__(
        self,
        hc_mult: int = 4,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(self, 
        mixes: torch.Tensor,      # [batch_num, seq_len, (2 + hc_mult) * hc_mult]
        hc_scale: torch.Tensor,   # [3]
        hc_base: torch.Tensor,    # [(2 + hc_mult) * hc_mult]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre, post, comb = torch.ops.rpu.hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            hc_mult = self.hc_mult,
            sinkhorn_iters = self.sinkhorn_iters,
            eps = self.eps,
        )
        return pre, post, comb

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
            # output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=False,
            tensor_parallel=tp,
            chip_mesh=tp_mesh[tp]
        )
        export_bc_file(module, output_file)
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)

def save_tensor_to_bin(tensor: torch.Tensor,
                       name: str):
    if tensor.dtype != torch.bfloat16:
        tensor.detach().cpu().numpy().tofile(f"{name}.bin")
    else:
        with open (f"{name}.bin", 'wb') as f:
            f.write(tensor.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes())

if __name__ == "__main__":

    batch_num = 1
    seq_len = 12
    hc_mult = 4
    sinkhorn_iters = 20
    eps = 1e-6
    dtype = torch.float32

    mixes = torch.randn((batch_num, seq_len, (2 + hc_mult) * hc_mult), dtype=dtype)
    hc_scale = torch.randn((3), dtype=dtype)
    hc_base = torch.randn(((2 + hc_mult) * hc_mult), dtype=dtype)

    if batch_num == 1:
        root_dir = "/qw-tcdata/zhangzhao/temp/test_hc_split_sinkhorn/"

    os.makedirs(root_dir, exist_ok=True)
    os.makedirs(f'{root_dir}/ref_data', exist_ok=True)

    input_list = [
        mixes,
        hc_scale,
        hc_base,
    ]

    # for i, item in enumerate(input_list):
    #     print(f"input{i}, shape: {item.shape}")
    #     save_tensor_to_bin(item, f"{root_dir}/ref_data/in{i}")

    hc_split_sinkhorn = TestHcSplitSinkHorn(hc_mult, 
                                            sinkhorn_iters,
                                            eps).eval()
    pre, post, comb = hc_split_sinkhorn.forward(
        mixes,
        hc_scale,
        hc_base
    )

    # output_list = [
    #     pre, 
    #     post, 
    #     comb
    # ]

    # for i, item in enumerate(output_list):
    #     print(f"output{i}, shape: {item.shape}")
    #     save_tensor_to_bin(item, f"{root_dir}/ref_data/out{i}_ref")

    prog = torch.export.export(
        hc_split_sinkhorn, 
        tuple(input_list), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    export_in_subprocess(prog, 1, f"{root_dir}/test_hc_split_sinkhorn.mlir")


    # cmodel vaild example
    # cp -r /qw-tcdata/zhangzhao/temp/test_hc_split_sinkhorn/ /login_home/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_gated_delta_rule --option=\"--codegen_path=test_gated_delta_rule--chip_num=1,1--debug_mode=1\" > ci_2_sglang.log 2>&1
