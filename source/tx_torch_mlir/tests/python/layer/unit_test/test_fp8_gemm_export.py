"""把自定义算子 rpu::fp8_gemm_op 下降(lower)到 torch IR。"""

import os
import torch
from torch import nn
import numpy as np

# 注册自定义算子 rpu::fp8_gemm_op
from torch_mlir.layer import tx_fp8_ops  # noqa: F401
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType

GROUP = 128
FP8_MAX = 448.0


def export_bc_file(module, filename):
    binary_data = module.operation.get_asm(binary=True)
    with open(filename, "wb") as f:
        f.write(binary_data)


def export_in_subprocess(model_trace, out_dir):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )
        export_bc_file(module, f"{out_dir}/test_fp8_gemm.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)
        print(e)


class TestFp8Gemm(nn.Module):
    def __init__(self, group: int = GROUP):
        super().__init__()
        self.group = group

    def forward(self, a, a_s, b, b_s) -> torch.Tensor:
        # C[M,N] = A[M,K] @ B[N,K]^T，block-wise FP8 反量化
        return torch.ops.rpu.fp8_gemm_op(a, a_s, b, b_s, self.group)


def _make_inputs(M, K, N, device="cpu", e8m0=False):
    """构造 fp8 输入 + block scale。e8m0=True 时 scale round 到 2 的幂并存 float8_e8m0fnu。"""
    a_real = torch.randn(M, K, dtype=torch.float32, device=device)
    b_real = torch.randn(N, K, dtype=torch.float32, device=device)

    ag = a_real.reshape(M, K // GROUP, GROUP)
    a_s = ag.abs().amax(dim=-1).clamp(min=1e-4) / FP8_MAX  # [M, K/GROUP]
    if e8m0:
        a_s = torch.pow(2.0, torch.ceil(torch.log2(a_s)))
    a = (
        (ag / a_s.unsqueeze(-1))
        .clamp(-FP8_MAX, FP8_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(M, K)
    )

    bg = b_real.reshape(N // GROUP, GROUP, K // GROUP, GROUP)
    b_s = bg.abs().amax(dim=(1, 3)).clamp(min=1e-4) / FP8_MAX  # [N/GROUP, K/GROUP]
    if e8m0:
        b_s = torch.pow(2.0, torch.ceil(torch.log2(b_s)))
    b = (
        (bg / b_s[:, None, :, None])
        .clamp(-FP8_MAX, FP8_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(N, K)
    )

    if e8m0:
        a_s = a_s.to(torch.float8_e8m0fnu)
        b_s = b_s.to(torch.float8_e8m0fnu)
    return a.contiguous(), a_s.contiguous(), b.contiguous(), b_s.contiguous()


def _run_export(M, K, N, e8m0):
    tag = "e8m0" if e8m0 else "fp32"
    print("\n" + "#" * 30 + f" scale={tag} " + "#" * 30)
    a, a_s, b, b_s = _make_inputs(M, K, N, e8m0=e8m0)
    model = TestFp8Gemm(GROUP).eval()
    output_tensor = model.forward(a, a_s, b, b_s)

    print("a:", a.shape, a.dtype, "| a_s:", a_s.shape, a_s.dtype)
    print("b:", b.shape, b.dtype, "| b_s:", b_s.shape, b_s.dtype)
    print("out:", output_tensor.shape, output_tensor.dtype)

    out_dir = f"test_fp8_gemm_{tag}"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(f"{out_dir}/ref_data", exist_ok=True)

    # fp8/e8m0 不能直接 tofile，存成 uint8 原始字节；fp32 scale 按原 dtype 存
    np.array(a.view(torch.uint8).cpu()).tofile(f"{out_dir}/ref_data/in0.bin")
    np.array(a_s.view(torch.uint8).cpu() if e8m0 else a_s.cpu()).tofile(
        f"{out_dir}/ref_data/in1.bin"
    )
    np.array(b.view(torch.uint8).cpu()).tofile(f"{out_dir}/ref_data/in2.bin")
    np.array(b_s.view(torch.uint8).cpu() if e8m0 else b_s.cpu()).tofile(
        f"{out_dir}/ref_data/in3.bin"
    )
    np.array(output_tensor.float().cpu()).tofile(f"{out_dir}/ref_data/out0_ref.bin")

    prog = torch.export.export(model, (a, a_s, b, b_s), strict=True)
    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)
    export_in_subprocess(prog, out_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="把 rpu::fp8_gemm_op 下降到 torch IR")
    parser.add_argument(
        "--scale",
        choices=["fp32", "e8m0", "both"],
        default="both",
        help="scale dtype：fp32 / e8m0 / both（默认 both）",
    )
    parser.add_argument("-M", type=int, default=256)
    parser.add_argument("-K", type=int, default=512)
    parser.add_argument("-N", type=int, default=512)
    args = parser.parse_args()

    modes = {"fp32": [False], "e8m0": [True], "both": [False, True]}[args.scale]
    for e8m0 in modes:
        _run_export(args.M, args.K, args.N, e8m0)
