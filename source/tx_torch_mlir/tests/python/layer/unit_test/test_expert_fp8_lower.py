"""单测: rpu::expert_mlp_w8a8_fp8_op 下降到 tx8be.ExpertKernel。

流程:
  1. nn.Module 包住 torch.ops.rpu.expert_mlp_w8a8_fp8_op
  2. eager 跑一遍拿参考输出，存 ref_data
  3. torch.export.export -> ExportedProgram
  4. fx.export_and_import(output_type=OutputType.TX8BE) 下降到 Tx8be Dialect
  5. 验证 IR 中包含 tx8be.ExpertKernel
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
import torch_mlir.layer.tx_fp8_ops  # noqa: F401  注册 rpu::expert_mlp_w8a8_fp8_op


def make_fp8_weight_2d(x: torch.Tensor, group_size: int = 128):
    """将 2D/3D tensor 做 2D block-wise FP8 量化。

    对 [*, M, N] 按 (group_size, group_size) tile 做 block-wise 量化：
      - 每 tile 共享一个 scale
      - scale shape: [*, M//g, N//g]
    用于 expert 权重的 2D scale（up/gate: [E, I, H], down: [E, H, I]）。
    """
    *D, M, N = x.shape
    x_f = x.reshape(-1, M, N).float()
    # 切分为 [*, M//g, g, N//g, g]
    x_g = x_f.reshape(-1, M // group_size, group_size, N // group_size, group_size)
    amax = (
        x_g.abs().amax(dim=(-3, -1), keepdim=True).clamp(min=1e-6)
    )  # [*, M//g, 1, N//g, 1]
    scale = amax / 448.0
    x_q = (x_g / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    x_q = x_q.reshape(-1, M, N).reshape(*D, M, N)
    scale = scale.squeeze((-3, -1))  # [*, M//g, N//g]
    return x_q, scale


class TestExpertMLPW8A8FP8(nn.Module):
    """包装 expert_mlp_w8a8_fp8_op 的 Module。"""

    def __init__(
        self,
        num_experts: int = 2,
        top_k: int = 2,
        hidden_dim: int = 256,
        intermediate_dim: int = 128,
        group_size: int = 128,
        swiglu_limit: float = 0.0,
        high_precision: int = 0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.group_size = group_size
        self.swiglu_limit = swiglu_limit
        self.high_precision = high_precision

        # 创建 FP8 权重: [E, I, H]
        w_up_f32 = (
            torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=torch.float32)
            * 0.1
        )
        w_gate_f32 = (
            torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=torch.float32)
            * 0.1
        )
        w_down_f32 = (
            torch.randn(num_experts, hidden_dim, intermediate_dim, dtype=torch.float32)
            * 0.1
        )

        w_up, s_up = make_fp8_weight_2d(w_up_f32, group_size)
        w_gate, s_gate = make_fp8_weight_2d(w_gate_f32, group_size)
        w_down, s_down = make_fp8_weight_2d(w_down_f32, group_size)

        self.register_buffer("up_gemm_weights", w_up)
        self.register_buffer("up_scales", s_up)
        self.register_buffer("gate_gemm_weights", w_gate)
        self.register_buffer("gate_scales", s_gate)
        self.register_buffer("down_gemm_weights", w_down)
        self.register_buffer("down_scales", s_down)

    def forward(self, input: torch.Tensor, expert_id: torch.Tensor) -> torch.Tensor:
        return torch.ops.rpu.expert_mlp_w8a8_fp8_op(
            input,
            expert_id,
            self.up_gemm_weights,
            self.up_scales,
            self.gate_gemm_weights,
            self.gate_scales,
            self.down_gemm_weights,
            self.down_scales,
            self.num_experts,
            self.top_k,
            self.swiglu_limit,
            self.high_precision,
            self.group_size,
        )


def _save_tensor(t: torch.Tensor, path: str):
    """保存 tensor 到 bin 文件，处理 FP8 等不能直接 numpy 的 dtype。"""
    t = t.detach().cpu()
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        np.array(t.view(torch.uint8)).tofile(path)
    elif t.dtype == torch.bfloat16:
        np.array(t.float()).tofile(path)
    else:
        np.array(t).tofile(path)


def test_expert_mlp_w8a8_fp8_lower(
    B: int = 1,
    S: int = 2,
    hidden_dim: int = 256,
    intermediate_dim: int = 512,
    num_experts: int = 2,
    top_k: int = 2,
    group_size: int = 128,
):
    """测试 expert_mlp_w8a8_fp8_op 下降到 tx8be.ExpertKernel。"""
    out_dir = "test_expert_mlp_w8a8_fp8"
    os.makedirs(f"{out_dir}/ref_data", exist_ok=True)

    # ---- 1. 创建模型和数据 -----------------------------------------------
    model = TestExpertMLPW8A8FP8(
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        group_size=group_size,
    ).eval()

    # 输入: [B, S, H]
    input_tensor = torch.randn(B, S, hidden_dim, dtype=torch.bfloat16)
    # expert_id: [B, S, K]  (每个 token 路由到 top_k 个 expert)
    expert_id = torch.randint(0, num_experts, (B, S, top_k), dtype=torch.long)

    print(f"input:      {tuple(input_tensor.shape)} {input_tensor.dtype}")
    print(f"expert_id:  {tuple(expert_id.shape)} {expert_id.dtype}")
    print(
        f"up_w:       {tuple(model.up_gemm_weights.shape)} {model.up_gemm_weights.dtype}"
    )
    print(f"up_s:       {tuple(model.up_scales.shape)} {model.up_scales.dtype}")
    print(
        f"gate_w:     {tuple(model.gate_gemm_weights.shape)} {model.gate_gemm_weights.dtype}"
    )
    print(f"gate_s:     {tuple(model.gate_scales.shape)} {model.gate_scales.dtype}")
    print(
        f"down_w:     {tuple(model.down_gemm_weights.shape)} {model.down_gemm_weights.dtype}"
    )
    print(f"down_s:     {tuple(model.down_scales.shape)} {model.down_scales.dtype}")

    # ---- 2. eager forward 获取参考输出 -----------------------------------
    with torch.no_grad():
        output = model(input_tensor, expert_id)

    print(f"output:     {tuple(output.shape)} {output.dtype}")
    print(f"out[:4]:    {output.flatten()[:4]}")

    # ---- 3. 保存参考数据 -------------------------------------------------
    _save_tensor(input_tensor, f"{out_dir}/ref_data/in0.bin")
    _save_tensor(expert_id, f"{out_dir}/ref_data/in1.bin")
    _save_tensor(output, f"{out_dir}/ref_data/out0_ref.bin")
    print(f"[ref_data] saved to {out_dir}/ref_data/")

    # ---- 4. 导出 FX graph -> Tx8be ---------------------------------------
    traced = symbolic_trace(model)

    prog = torch.export.export(traced, (input_tensor, expert_id), strict=False)

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    module = fx.export_and_import(
        prog,
        output_type=OutputType.TX8BE,
        enable_ir_printing=True,
        verbose=True,
    )

    # ---- 5. 写出 .mlir 文件 -----------------------------------------------
    binary_data = module.operation.get_asm(binary=True)
    with open(f"{out_dir}/test_expert_mlp_w8a8_fp8.mlir", "wb") as f:
        f.write(binary_data)

    # ---- 6. 验证下降结果 -------------------------------------------------
    asm_text = module.operation.get_asm(binary=False)
    if "tx8be.ExpertKernel" in asm_text:
        print(f"\n{'='*20} LOWERING SUCCESS: tx8be.ExpertKernel found {'='*20}")
    else:
        print(f"\n{'='*20} LOWERING FAILED: tx8be.ExpertKernel NOT found {'='*20}")
        sys.exit(1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Test rpu::expert_mlp_w8a8_fp8_op lowering to tx8be.ExpertKernel"
    )
    parser.add_argument("-B", type=int, default=1, help="batch size")
    parser.add_argument("-S", type=int, default=2, help="sequence length")
    parser.add_argument("--hidden-dim", type=int, default=256, help="hidden dimension")
    parser.add_argument(
        "--intermediate-dim", type=int, default=512, help="intermediate dimension"
    )
    parser.add_argument("--num-experts", type=int, default=2, help="number of experts")
    parser.add_argument("--top-k", type=int, default=2, help="top k experts per token")
    parser.add_argument(
        "--group-size", type=int, default=128, help="quantization block size"
    )
    args = parser.parse_args()

    test_expert_mlp_w8a8_fp8_lower(
        B=args.B,
        S=args.S,
        hidden_dim=args.hidden_dim,
        intermediate_dim=args.intermediate_dim,
        num_experts=args.num_experts,
        top_k=args.top_k,
        group_size=args.group_size,
    )
