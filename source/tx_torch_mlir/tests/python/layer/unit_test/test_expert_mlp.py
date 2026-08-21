import os
import torch
import torch.nn as nn


class TestExpertMLP(nn.Module):
    """
    Expert Kernel module for Mixture of Experts (MoE).

    Current op contract:
      torch.ops.rpu.expert_mlp_op(
          input_tensor,
          expert_id,
          packed_up,      # [E, I, H] or TP-sharded [E, I/tp, H]
          packed_gate,    # [E, I, H] or TP-sharded [E, I/tp, H]
          packed_down,    # [E, H, I] or TP-sharded [E, H, I/tp]
          expert_total_num,
          expert_select_num,
      )

    TP rule:
      up/gate split on dim=1
      down    split on dim=2
    """

    def __init__(
        self,
        feat_dim: int,
        intermediate_size: int,
        expert_total_num: int = 8,
        expert_select_num: int = 2,
        dtype: torch.dtype = torch.float16,
        enable_tp: bool = False,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        reduce_output: bool = False,
        seed: int = 0,
        swiglu_limit: float = 0.0,
        high_precision: int = 0
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.intermediate_size = intermediate_size
        self.expert_total_num = expert_total_num
        self.expert_select_num = expert_select_num
        self.dtype = dtype

        self.enable_tp = enable_tp
        self.tp_rank = tp_rank
        self.tp_world_size = tp_world_size
        self.reduce_output = reduce_output
        self.seed = seed
        self.swiglu_limit = swiglu_limit
        self.high_precision = high_precision

        if self.enable_tp:
            assert self.tp_world_size >= 1
            assert 0 <= self.tp_rank < self.tp_world_size
            assert self.intermediate_size % self.tp_world_size == 0, (
                f"intermediate_size({self.intermediate_size}) must be divisible by "
                f"tp_world_size({self.tp_world_size})"
            )

        torch.manual_seed(self.seed)
        self._create_weights()

    def _create_weights(self):
        # packed_up   : [E, I, H]
        # packed_gate : [E, I, H]
        # packed_down : [E, H, I]
        up = torch.randn(
            (self.expert_total_num, self.intermediate_size, self.feat_dim),
            dtype=self.dtype,
        ) * 0.02

        gate = torch.randn(
            (self.expert_total_num, self.intermediate_size, self.feat_dim),
            dtype=self.dtype,
        ) * 0.02

        down = torch.randn(
            (self.expert_total_num, self.feat_dim, self.intermediate_size),
            dtype=self.dtype,
        ) * 0.02

        self.packed_up = nn.Parameter(up.detach(), requires_grad=False)
        self.packed_gate = nn.Parameter(gate.detach(), requires_grad=False)
        self.packed_down = nn.Parameter(down.detach(), requires_grad=False)

    def _normalize_inputs(
        self,
        input_tensor: torch.Tensor,
        expert_id: torch.Tensor,
    ):
        if input_tensor.dim() == 2:
            input_tensor = input_tensor.unsqueeze(0)

        if expert_id.dim() == 2:
            expert_id = expert_id.unsqueeze(0)

        if expert_id.dtype != torch.int32:
            expert_id = expert_id.to(torch.int32)

        return input_tensor, expert_id

    def _split_for_tp(self):
        """
        Return TP shards:
          packed_up_shards   : tuple of [E, I/tp, H]
          packed_gate_shards : tuple of [E, I/tp, H]
          packed_down_shards : tuple of [E, H, I/tp]
        """
        if not self.enable_tp or self.tp_world_size == 1:
            return (self.packed_up,), (self.packed_gate,), (self.packed_down,)

        shard = self.intermediate_size // self.tp_world_size

        packed_up_shards = torch.ops.rpu.split_op(self.packed_up, shard, dim=1)
        packed_gate_shards = torch.ops.rpu.split_op(self.packed_gate, shard, dim=1)
        packed_down_shards = torch.ops.rpu.split_op(self.packed_down, shard, dim=2)

        return packed_up_shards, packed_gate_shards, packed_down_shards

    def forward(self, input_tensor: torch.Tensor, expert_id: torch.Tensor) -> torch.Tensor:
        input_tensor, expert_id = self._normalize_inputs(input_tensor, expert_id)

        # 非 TP：直接走 packed 3 权重
        if not self.enable_tp or self.tp_world_size == 1:
            out = torch.ops.rpu.expert_mlp_op(
                input_tensor,
                expert_id,
                self.packed_up,
                self.packed_gate,
                self.packed_down,
                self.expert_total_num,
                self.expert_select_num,
                self.swiglu_limit,
                self.high_precision,
            )
            return out

        # TP：对 packed_up / packed_gate / packed_down 分别切分
        packed_up_shards, packed_gate_shards, packed_down_shards = self._split_for_tp()

        if not self.reduce_output:
            out = torch.ops.rpu.expert_mlp_op(
                input_tensor,
                expert_id,
                packed_up_shards[self.tp_rank],
                packed_gate_shards[self.tp_rank],
                packed_down_shards[self.tp_rank],
                self.expert_total_num,
                self.expert_select_num,
            )
            return out

        outputs = []
        for tp_idx in range(self.tp_world_size):
            out = torch.ops.rpu.expert_mlp_op(
                input_tensor,
                expert_id,
                packed_up_shards[tp_idx],
                packed_gate_shards[tp_idx],
                packed_down_shards[tp_idx],
                self.expert_total_num,
                self.expert_select_num,
            )
            outputs.append(out)

        return torch.ops.rpu.reduce_sum_op(outputs, self.tp_world_size)


def main():
    import torch_mlir.layer.tx_ops
    from torch_mlir import fx
    from torch_mlir.compiler_utils import OutputType

    def export_bc_file(module, filename: str):
        binary_data = module.operation.get_asm(binary=True)
        with open(filename, "wb") as f:
            f.write(binary_data)

    # -----------------------
    # Test configuration
    # -----------------------
    seq_len = 32
    feat_dim = 64
    intermediate_size = 64
    expert_total_num = 8
    expert_select_num = 2
    dtype = torch.float16

    tp_world_size = int(os.environ.get("TP_WORLD_SIZE", "1"))
    tp_rank = int(os.environ.get("TP_RANK", "0"))
    enable_tp = tp_world_size > 1

    reduce_output = False
    swiglu_limit = 10.0 # from deepseek V4 safetensor config.json
    high_precision = 1
    input_tensor = torch.randn((1, seq_len, feat_dim), dtype=dtype)
    expert_id = torch.randint(
        0,
        expert_total_num,
        (1, seq_len, expert_select_num),
        dtype=torch.int32,
    )

    expert_mlp = TestExpertMLP(
        feat_dim=feat_dim,
        intermediate_size=intermediate_size,
        expert_total_num=expert_total_num,
        expert_select_num=expert_select_num,
        dtype=dtype,
        enable_tp=enable_tp,
        tp_rank=tp_rank,
        tp_world_size=tp_world_size,
        reduce_output=reduce_output,
        seed=0,
        swiglu_limit=swiglu_limit,
        high_precision=high_precision,
    ).eval()

    output_tensor = expert_mlp(input_tensor, expert_id)

    print(f"TP enable/rank/world: {enable_tp} {tp_rank}/{tp_world_size}")
    print(f"reduce_output: {reduce_output}")
    print(f"Input shape:     {tuple(input_tensor.shape)}")
    print(f"Expert ID shape: {tuple(expert_id.shape)}")
    print(f"packed_up shape:   {tuple(expert_mlp.packed_up.shape)}")
    print(f"packed_gate shape: {tuple(expert_mlp.packed_gate.shape)}")
    print(f"packed_down shape: {tuple(expert_mlp.packed_down.shape)}")
    print(f"Output shape:    {tuple(output_tensor.shape)}")

    out_root = f"test_expert_mlp_tp_rank{tp_rank}"
    os.makedirs(f"{out_root}/ref_data", exist_ok=True)

    input_tensor.cpu().numpy().tofile(f"{out_root}/ref_data/in0.bin")
    expert_id.cpu().numpy().tofile(f"{out_root}/ref_data/in1.bin")
    output_tensor.cpu().numpy().tofile(f"{out_root}/ref_data/out0_ref.bin")

    prog = torch.export.export(
        expert_mlp,
        (input_tensor, expert_id),
        strict=False,
    )

    print("=" * 20 + " exported_program " + "=" * 20)
    # print(prog)
    mlir_file = f"{out_root}/test_expert_mlp_tp.mlir"
    try:
        module = fx.export_and_import(
            prog,
            output_type=OutputType.TX8BE,
            enable_ir_printing=False,
            verbose=False,
            tensor_parallel=tp_world_size,
            chip_mesh=(1, tp_world_size),
        )
        # print(module)
        export_bc_file(module, mlir_file)
        print("=" * 20 + " exported_success " + "=" * 20)
    except Exception as e:
        print("=" * 20 + " exported_fail " + "=" * 20)
        print(f"Error: {e}")
    # 读取生成的 MLIR 文件
    with open(mlir_file, 'rb') as f:
        mlir_content = f.read()

    try:
        decoded = mlir_content[:1800].decode('utf-8', errors='ignore')
        print("生成的 MLIR 文件前1800字节:")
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