import os
import torch
from torch import nn
from torch.nn.parameter import Parameter


class TestQuantExpertMLP(nn.Module):
    """
    Quant expert Kernel module for Mixture of Experts (MoE).

    FINAL weight layout contract (DO NOT CHANGE):
      gemm_weights = [up0, gate0, down0, up1, gate1, down1, ...]
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        expert_total_num: int = 8,
        expert_select_num: int = 2,
        weight_width: int = 4,
        group_size: int = 2,
        dtype: torch.dtype = torch.bfloat16,
        swiglu_limit: float = 0.0,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.expert_total_num = expert_total_num
        self.expert_select_num = expert_select_num
        self.weight_width = weight_width
        self.group_size = group_size
        self.swiglu_limit = swiglu_limit
        self._create_weights()  

    def _create_weights(self):
        input_scales = torch.randn((1,), dtype=self.dtype) * 100.0
        up_qweight = torch.randint(low = -128, high = 127, size =
         (self.expert_total_num, self.hidden_size, self.intermediate_size),
         dtype = torch.int8
        )
        gate_qweight = torch.randint(low = -128, high = 127, size =
            (self.expert_total_num, self.hidden_size, self.intermediate_size),
            dtype=torch.int8
        )
        down_qweight = torch.randint(low = 100, high = 10000, size =
            (self.expert_total_num, self.intermediate_size, self.hidden_size//self.weight_width),
            dtype=torch.int32
        )
        up_zeros = torch.randn(
            (self.expert_total_num, 1, self.intermediate_size),
            dtype=torch.float32
        ) * 0.02
        up_scales = torch.randn(
            (self.expert_total_num, self.intermediate_size),
            dtype=torch.float32
        ) * 0.02
        gate_zeros = torch.randn(
            (self.expert_total_num, 1, self.intermediate_size),
            dtype=torch.float32
        ) * 0.02
        gate_scales = torch.randn(
            (self.expert_total_num, self.intermediate_size),
            dtype=torch.float32
        ) * 0.02
        down_zeros = torch.zeros(
            (self.expert_total_num, self.intermediate_size//self.group_size, self.hidden_size//self.weight_width),
            dtype=torch.int32
        )
        down_scales = torch.randn(
            (self.expert_total_num, self.intermediate_size//self.group_size, self.hidden_size),
            dtype=torch.bfloat16
        ) * 0.02
        self.input_scales = nn.Parameter(input_scales.detach(), requires_grad=False)
        self.packed_up_qweight = nn.Parameter(up_qweight.detach(), requires_grad=False)
        self.packed_up_zeros = nn.Parameter(up_zeros.detach(), requires_grad=False)
        self.packed_up_scales = nn.Parameter(up_scales.detach(), requires_grad=False)
        self.packed_gate_qweight = nn.Parameter(gate_qweight.detach(), requires_grad=False)
        self.packed_gate_zeros = nn.Parameter(gate_zeros.detach(), requires_grad=False)
        self.packed_gate_scales = nn.Parameter(gate_scales.detach(), requires_grad=False)
        self.packed_down_qweight = nn.Parameter(down_qweight.detach(), requires_grad=False)
        self.packed_down_zeros = nn.Parameter(down_zeros.detach(), requires_grad=False)
        self.packed_down_scales = nn.Parameter(down_scales.detach(), requires_grad=False)

    def forward(self, input_tensor: torch.Tensor, expert_id: torch.Tensor) -> torch.Tensor:
        if input_tensor.dim() == 2:
            input_tensor = input_tensor.unsqueeze(0)
        if expert_id.dim() == 2:
            expert_id = expert_id.unsqueeze(0)
        if expert_id.dtype != torch.int32:
            expert_id = expert_id.to(torch.int32)

        # NOTE: torch.ops.rpu.expert_mlp_op must have been registered (tx_ops imported)
        out = torch.ops.rpu.expert_mlp_quant_op(
            input_tensor,
            expert_id,
            None,
            self.input_scales,
            self.packed_up_qweight,            
            self.packed_up_scales,
            self.packed_gate_qweight,
            self.packed_gate_scales,
            self.packed_down_qweight,
            self.packed_down_zeros,
            self.packed_down_scales,
            self.expert_total_num,
            self.expert_select_num,
            None,
            None,
            self.swiglu_limit
        )
        return out


def main():
    import numpy as np
    from torch_mlir import fx
    from torch_mlir.compiler_utils import OutputType
    import torch_mlir.layer.tx_ops

    def export_bc_file(module, filename: str):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)

    # -----------------------
    # Test configuration
    # -----------------------
    seq_len = 1
    hidden_size = 16
    intermediate_size = 8
    expert_total_num = 4
    expert_select_num = 1
    weight_width = 4
    group_size = 2
    dtype = torch.bfloat16
    swiglu_limit = 10.0 # from deepseek V4 safetensor config.json
    
    input_tensor = torch.randn((1, seq_len, hidden_size), dtype=dtype)
    expert_id = torch.randint(0, expert_total_num, (1, seq_len, expert_select_num), dtype=torch.int32)

    quant_expert_mlp = TestQuantExpertMLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        expert_total_num=expert_total_num,
        expert_select_num=expert_select_num,
        weight_width=weight_width,
        group_size=group_size,
        dtype=dtype,
        swiglu_limit=swiglu_limit,
    ).eval()

    output_tensor = quant_expert_mlp(input_tensor, expert_id)
    print(f"Input shape:     {input_tensor.shape}")
    print(f"Expert ID shape: {expert_id.shape}")
    print(f"Output shape:    {output_tensor.shape}")

    out_root = f"test_quant_expert_mlp_tp_rank1"
    os.makedirs(f"{out_root}/ref_data", exist_ok=True)

    input_tensor.cpu().float().numpy().tofile(f"{out_root}/ref_data/in0.bin")
    expert_id.cpu().numpy().tofile(f"{out_root}/ref_data/in1.bin")
    output_tensor.cpu().float().numpy().tofile(f"{out_root}/ref_data/out0_ref.bin")

    prog = torch.export.export(
        quant_expert_mlp,
        (input_tensor, expert_id),
        strict=False,
    )
    print("=" * 20 + "exported_program" + "=" * 20)
    # print(prog)
    mlir_file = f"{out_root}/test_quant_expert_mlp_tp.mlir"
    try:
        module = fx.export_and_import(
            prog,
            output_type=OutputType.TX8BE,
            enable_ir_printing=False,
            verbose=False,
            tensor_parallel=1,
            chip_mesh=(1, 1)
        )
        # print(module)
        export_bc_file(module, mlir_file)
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)
        print(f"Error: {e}")
    # 读取生成的 MLIR 文件
    with open(mlir_file, 'rb') as f:
        mlir_content = f.read()

    try:
        decoded = mlir_content[:3500].decode('utf-8', errors='ignore')
        print("生成的 MLIR 文件前3500字节:")
        print(decoded)
    except:
        print("无法解码 MLIR 文件内容")

if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    main()
