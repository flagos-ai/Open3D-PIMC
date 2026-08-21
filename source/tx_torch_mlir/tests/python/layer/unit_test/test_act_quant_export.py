"""把自定义算子 rpu::act_quant_op 下降(lower)到 torch IR。

参照 test_fp8_gemm_export.py 的流程：
  1. nn.Module 包住 torch.ops.rpu.act_quant_op
  2. eager 跑一遍拿参考输出，存 ref_data
  3. torch.export.export(strict=True) -> ExportedProgram
  4. fx.export_and_import(output_type=OutputType.TORCH) 下降到 torch IR
  5. 写出 .mlir

act_quant_op(Tensor x, int block_size=128, str? scale_fmt=None,
             ScalarType? scale_dtype=None, bool inplace=False) -> (Tensor, Tensor)
  - inplace=False: (y_fp8, scale)
  - inplace=True : (反量化 bf16, scale)
  - scale_fmt="ue8m0" + scale_dtype=float8_e8m0fnu -> e8m0 scale

运行：
  export PYTHONPATH=/nvme4/chenhao1/gerrit/tx_torch_mlir/build/python_packages/torch_mlir
  cd /nvme4/chenhao1/gerrit/tx_torch_mlir/tests/python/layer/unit_test
  python test_act_quant_export.py --scale fp32        # fp32 scale
  python test_act_quant_export.py --scale e8m0        # e8m0 scale
  python test_act_quant_export.py --inplace           # inplace 反量化
"""

import os
import torch
from torch import nn
import numpy as np

# 注册自定义算子 rpu::act_quant_op
from torch_mlir.layer import tx_quant_ops  # noqa: F401
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType

BLOCK = 128


def export_bc_file(module, filename):
    binary_data = module.operation.get_asm(binary=True)
    with open(filename, "wb") as f:
        f.write(binary_data)


def export_in_subprocess(model_trace, out_dir):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TORCH,
            enable_ir_printing=True,
            verbose=True,
        )
        export_bc_file(module, f"{out_dir}/test_act_quant.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)
        print(e)


class TestActQuant(nn.Module):
    def __init__(self, block_size, scale_dtype):
        super().__init__()
        self.block_size = block_size
        self.scale_dtype = scale_dtype

    def forward(self, x):
        return torch.ops.rpu.act_quant_a_op(
            x, self.block_size, self.block_size//32, self.scale_dtype
        )


def _run_export(M, N, scale):
    e8m0 = scale == "e8m0"
    scale_dtype = torch.float8_e8m0fnu if e8m0 else None
    tag = f"{scale}{''}"
    print("\n" + "#" * 28 + f" {tag} " + "#" * 28)

    x = torch.randn(M, N, dtype=torch.bfloat16)
    model = TestActQuant(BLOCK, scale_dtype).eval()
    y, s = model.forward(x)

    print("x:", tuple(x.shape), x.dtype)
    print("y:", tuple(y.shape), y.dtype, "| scale:", tuple(s.shape), s.dtype)

    out_dir = f"test_act_quant_{tag}"
    os.makedirs(f"{out_dir}/ref_data", exist_ok=True)
    # fp8/e8m0 不能直接 tofile，存 uint8 原始字节；bf16/fp32 按原 dtype
    def _save(t, path):
        t = t.cpu()
        if t.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            t = t.view(torch.uint8)
        np.array(t.float() if t.dtype == torch.bfloat16 else t).tofile(path)
    _save(x, f"{out_dir}/ref_data/in0.bin")
    _save(y, f"{out_dir}/ref_data/out0_ref.bin")
    _save(s, f"{out_dir}/ref_data/out1_ref.bin")

    prog = torch.export.export(model, (x,), strict=True)
    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)
    export_in_subprocess(prog, out_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="把 rpu::act_quant_op 下降到 torch IR")
    parser.add_argument("--scale", choices=["fp32", "e8m0", "both"], default="both",
                        help="scale dtype：fp32 / e8m0 / both（默认 both）")
    parser.add_argument("-M", type=int, default=256)
    parser.add_argument("-N", type=int, default=512)
    args = parser.parse_args()

    modes = {"fp32": ["fp32"], "e8m0": ["e8m0"], "both": ["fp32", "e8m0"]}[args.scale]
    for scale in modes:
        _run_export(args.M, args.N, scale)
