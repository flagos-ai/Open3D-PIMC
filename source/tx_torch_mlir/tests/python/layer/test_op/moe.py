import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear
from torch_mlir.common.utils import (
    extract_layer_index,
    get_layer_id,
    add_prefix,
    make_layers,
    default_weight_loader,
)


@dataclass
class MoEOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    dtype: str = "bf16"
    seed: int = 0
    hidden_size: int = 32
    intermediate_size: int = 64
    expert_total_num: int = 256
    expert_select_num: int = 8
    shared_expert_num: int = 0
    n_groups: int = 8
    topk_groups: int = 4
    route_scale: float = 2.5

    # tp个数
    tp: int = 1
    # x,y方向chip数
    chip_num: list[int] = field(default_factory=list)

    def __post_init__(self):
        B, S, H = self.lshape
        if not self.oshape:
            self.oshape = [B, S, H]
        assert H == self.hidden_size
        assert self.expert_total_num % self.n_groups == 0
        group_size = self.expert_total_num // self.n_groups
        assert self.expert_select_num <= group_size, (
            f"expert_select_num ({self.expert_select_num}) "
            f"must <= experts per group ({group_size})"
        )

    @property
    def num_inputs(self) -> int:
        return 1


class TestMoE(BaseTestOp):
    CONFIG_CLS = MoEOpConfig

    def _init_params(self):
        if not isinstance(self.config, MoEOpConfig):
            self.config = MoEOpConfig.from_dict(vars(self.config))
        torch.manual_seed(self.config.seed)

    def _create_weights(self):
        cfg = self.config
        in_dtype = self.get_input_dtypes()[0]

        # gate
        self.gate_w = nn.Parameter(
            torch.randn(cfg.hidden_size, cfg.expert_total_num, dtype=in_dtype) * 0.02,
            requires_grad=False,
        )
        self.gate_bias = nn.Parameter(
            torch.randn(cfg.expert_total_num, dtype=torch.float32),
            requires_grad=False,
        )

        # experts packed weights
        # packed_up   : [E, I, H]
        # packed_gate : [E, I, H]
        # packed_down : [E, H, I]
        packed_up = (
            torch.randn(
                cfg.expert_total_num,
                cfg.intermediate_size,
                cfg.hidden_size,
                dtype=in_dtype,
            )
            * 0.02
        )

        packed_gate = (
            torch.randn(
                cfg.expert_total_num,
                cfg.intermediate_size,
                cfg.hidden_size,
                dtype=in_dtype,
            )
            * 0.02
        )

        packed_down = (
            torch.randn(
                cfg.expert_total_num,
                cfg.hidden_size,
                cfg.intermediate_size,
                dtype=in_dtype,
            )
            * 0.02
        )

        self.packed_up = nn.Parameter(packed_up, requires_grad=False)
        self.packed_gate = nn.Parameter(packed_gate, requires_grad=False)
        self.packed_down = nn.Parameter(packed_down, requires_grad=False)

        if cfg.shared_expert_num > 0:
            self.shared_gate_proj = TxLinear(
                cfg.hidden_size,
                cfg.intermediate_size,
                bias=False,
                quant_config=None,
                params_dtype=in_dtype,
                pretraining_tp=cfg.tp,
                tp_dim=0,
                prefix=add_prefix("shared_gate_proj", ""),
            )
            self.shared_gate_proj.weight.data = (
                torch.randn(cfg.intermediate_size, cfg.hidden_size, dtype=in_dtype)
                * 0.02
            )

            self.shared_up_proj = TxLinear(
                cfg.hidden_size,
                cfg.intermediate_size,
                bias=False,
                quant_config=None,
                params_dtype=in_dtype,
                pretraining_tp=cfg.tp,
                tp_dim=0,
                prefix=add_prefix("shared_up_proj", ""),
            )
            self.shared_up_proj.weight.data = (
                torch.randn(cfg.intermediate_size, cfg.hidden_size, dtype=in_dtype)
                * 0.02
            )

            self.shared_down_proj = TxLinear(
                cfg.intermediate_size,
                cfg.hidden_size,
                bias=False,
                quant_config=None,
                params_dtype=in_dtype,
                pretraining_tp=cfg.tp,
                tp_dim=1,
                prefix=add_prefix("shared_down_proj", ""),
            )
            self.shared_down_proj.weight.data = (
                torch.randn(cfg.hidden_size, cfg.intermediate_size, dtype=in_dtype)
                * 0.02
            )

    def _split_packed_expert_weights(self):
        cfg = self.config
        if cfg.tp == 1:
            return (self.packed_up,), (self.packed_gate,), (self.packed_down,)

        shard = cfg.intermediate_size // cfg.tp

        # up/gate: [E, I, H] 按 dim=1 切
        packed_up_shards = torch.ops.rpu.split_op(self.packed_up, shard, dim=1)
        packed_gate_shards = torch.ops.rpu.split_op(self.packed_gate, shard, dim=1)

        # down: [E, H, I] 按 dim=2 切
        packed_down_shards = torch.ops.rpu.split_op(self.packed_down, shard, dim=2)

        return packed_up_shards, packed_gate_shards, packed_down_shards

    # -------------------------------------------------
    # Forward
    # -------------------------------------------------
    # MoE Forward Flow:
    #    x
    #    ↓
    #   Gate GEMM (x @ gate_w)
    #    ↓
    #   Sigmoid
    #    ↓
    #   GateTopK
    #     ├─ weights
    #     └─ indices
    #    ↓
    #   Expert MLP (routed by indices)
    #    ↓
    #   Combine (weighted reduce)
    #    ↓
    #   Shared Expert (all tokens go through)
    #    ↓
    #   Add (MoE output + Shared Expert output)
    #    ↓
    #   out
    #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        B, S, H = x.shape

        scores = torch.matmul(x.view(-1, H), self.gate_w).view(
            B, S, cfg.expert_total_num
        )
        scores = torch.sigmoid(scores)

        weights, indices = torch.ops.rpu.gate_topk_op(
            scores,
            self.gate_bias,
            cfg.n_groups,
            cfg.topk_groups,
            cfg.expert_select_num,
            cfg.route_scale,
        )

        # -------------------------
        # Routed experts
        # -------------------------
        if cfg.tp > 1:
            packed_up_shards, packed_gate_shards, packed_down_shards = (
                self._split_packed_expert_weights()
            )

            split_outs = []
            for tp_idx in range(cfg.tp):
                expert_out = torch.ops.rpu.expert_mlp_op(
                    x,
                    indices,
                    packed_up_shards[tp_idx],
                    packed_gate_shards[tp_idx],
                    packed_down_shards[tp_idx],
                    cfg.expert_total_num,
                    cfg.expert_select_num,
                )

                moe_out = torch.ops.rpu.combine_expert_op(
                    expert_out,
                    weights,
                    cfg.expert_select_num,
                )
                split_outs.append(moe_out)
        else:
            expert_out = torch.ops.rpu.expert_mlp_op(
                x,
                indices,
                self.packed_up,
                self.packed_gate,
                self.packed_down,
                cfg.expert_total_num,
                cfg.expert_select_num,
            )

            out = torch.ops.rpu.combine_expert_op(
                expert_out,
                weights,
                cfg.expert_select_num,
            )

        # -------------------------
        # Shared expert
        # -------------------------
        if cfg.shared_expert_num > 0 and hasattr(self, "shared_gate_proj"):
            if cfg.tp > 1:
                gate_args = self.shared_gate_proj.get_slice_args()
                up_args = self.shared_up_proj.get_slice_args()
                down_args = self.shared_down_proj.get_slice_args()

                gate_proj = [
                    self.shared_gate_proj(x, **gate_args[i]) for i in range(cfg.tp)
                ]
                up_proj = [self.shared_up_proj(x, **up_args[i]) for i in range(cfg.tp)]

                intermediate_states = [
                    torch.sigmoid(gate_proj[i]) * up_proj[i] for i in range(cfg.tp)
                ]

                down_proj = [
                    self.shared_down_proj(intermediate_states[i], **down_args[i])
                    for i in range(cfg.tp)
                ]

                split_outs = [split_outs[i] + down_proj[i] for i in range(cfg.tp)]
                out = torch.ops.rpu.reduce_sum_op(split_outs, cfg.tp)

            else:
                shared_out = self.shared_down_proj(
                    torch.sigmoid(self.shared_gate_proj(x)) * self.shared_up_proj(x)
                )
                out = out + shared_out

        elif cfg.tp > 1:
            out = torch.ops.rpu.reduce_sum_op(split_outs, cfg.tp)

        return out

    def gen_input_data(self):
        return [torch.randn(self.config.lshape, dtype=self.get_input_dtypes()[0])]

    @classmethod
    def create_test_cases(cls):
        hidden_size = 64
        return [
            MoEOpConfig(
                lshape=[1, 16, hidden_size],
                oshape=[1, 16, hidden_size],
                dtype="bf16",
                hidden_size=hidden_size,
                intermediate_size=128,
                expert_total_num=256,
                expert_select_num=8,
                shared_expert_num=1,
                n_groups=8,
                topk_groups=4,
                route_scale=2.5,
                tp=2,
                chip_num=[1, 2],
            ),
            MoEOpConfig(
                lshape=[1, 16, hidden_size],
                oshape=[1, 16, hidden_size],
                dtype="bf16",
                hidden_size=hidden_size,
                intermediate_size=256,
                expert_total_num=256,
                expert_select_num=8,
                shared_expert_num=1,
                n_groups=8,
                topk_groups=4,
                route_scale=2.5,
                tp=1,
                chip_num=[1, 1],
            ),
        ]
