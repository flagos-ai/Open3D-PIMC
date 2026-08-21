"""单测: rpu::act_quant_a_op 下降到 tx8be.Quant3。

流程:
  1. nn.Module 包住 torch.ops.rpu.act_quant_a_op
  2. eager 跑一遍拿参考输出 (y_fp8, scale)，存 ref_data
  3. torch.export.export -> ExportedProgram
  4. fx.export_and_import(output_type=OutputType.TX8BE) 下降到 Tx8be Dialect
  5. 验证 IR 中包含 tx8be.Quant3
  6. 写出 .mlir
"""

import torch
from torch import nn
from torch.fx import symbolic_trace
import numpy as np
import os
import sys
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType
import torch_mlir.layer.tx_fp8_ops  # noqa: F401  注册 rpu::act_quant_op


class TestActQuantA(nn.Module):
    """包装 act_quant_a_op 的 Module。"""

    def __init__(self, block_size: int = 128, broadcast_num: int = 1):
        super().__init__()
        self.block_size = block_size
        self.broadcast_num = broadcast_num

    def forward(self, x: torch.Tensor):
        y, scale = torch.ops.rpu.act_quant_a_op(x, self.block_size, self.broadcast_num)
        return y, scale


def _save_tensor(t: torch.Tensor, path: str):
    """保存 tensor 到 bin 文件，处理 FP8 等不能直接 numpy 的 dtype。"""
    t = t.detach().cpu()
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        # FP8 -> uint8 reinterpret（numpy 不支持 FP8）
        np.array(t.view(torch.uint8)).tofile(path)
    elif t.dtype == torch.bfloat16:
        np.array(t.float()).tofile(path)
    else:
        np.array(t).tofile(path)


def test_act_quant_a_lower(
    M: int = 1, N: int = 256, block_size: int = 128, broadcast_num: int = 1
):
    """测试 act_quant_a_op 下降到 Tx8be。

    Args:
        M: batch dimension
        N: hidden dimension (必须是 block_size 的倍数)
        block_size: 量化块大小
        broadcast_num: scale broadcast 倍数
    """
    assert N % block_size == 0, f"N={N} 必须是 block_size={block_size} 的倍数"

    out_dir = "test_act_quant_a_lower"
    os.makedirs(f"{out_dir}/ref_data", exist_ok=True)

    # ---- 1. eager forward 获取参考输出 ---------------------------------
    x = torch.randn(M, N, dtype=torch.bfloat16)
    model = TestActQuantA(block_size, broadcast_num).eval()

    with torch.no_grad():
        y, scale = model(x)

    print(f"x:      {tuple(x.shape)} {x.dtype}")
    print(f"y:      {tuple(y.shape)} {y.dtype}")
    print(f"scale:  {tuple(scale.shape)} {scale.dtype}")
    print(f"y[:4]:  {y.flatten()[:4]}")
    print(f"s[:4]:  {scale.flatten()[:4]}")

    # ---- 2. 保存参考数据 -----------------------------------------------
    _save_tensor(x, f"{out_dir}/ref_data/in0.bin")
    _save_tensor(y, f"{out_dir}/ref_data/out0_ref.bin")
    _save_tensor(scale, f"{out_dir}/ref_data/out1_ref.bin")
    print(f"[ref_data] saved to {out_dir}/ref_data/")

    # ---- 3. 导出 FX graph -> Tx8be --------------------------------------
    traced = symbolic_trace(model)
    prog = torch.export.export(traced, (x,), strict=False)

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    # ---- 4. 写出 .mlir 文件 ---------------------------------------------
    binary_data = module.operation.get_asm(binary=True)
    with open(f"{out_dir}/test_act_quant_a_lower.mlir", "wb") as f:
        f.write(binary_data)

    # ---- 5. 验证下降结果 -----------------------------------------------
    asm_text = module.operation.get_asm(binary=False)
    if "tx8be.Quant3" in asm_text:
        print(f"\n{'='*20} LOWERING SUCCESS: tx8be.Quant3 found {'='*20}")
    else:
        print(f"\n{'='*20} LOWERING FAILED: tx8be.Quant3 NOT found {'='*20}")
        sys.exit(1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Test rpu::act_quant_a_op lowering to tx8be.Quant3"
    )
    parser.add_argument("-M", type=int, default=1, help="batch size")
    parser.add_argument("-N", type=int, default=256, help="hidden dimension")
    parser.add_argument(
        "--block-size", type=int, default=128, help="quantization block size"
    )
    parser.add_argument(
        "--broadcast-num", type=int, default=1, help="scale broadcast 倍数"
    )
    args = parser.parse_args()

    test_act_quant_a_lower(
        M=args.M, N=args.N, block_size=args.block_size, broadcast_num=args.broadcast_num
    )
