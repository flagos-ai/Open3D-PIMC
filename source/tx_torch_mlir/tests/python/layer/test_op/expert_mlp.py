import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class ExpertMLPOpConfig(BaseOpConfig):
    lshape: List[int]
    expert_id_shape: List[int]
    oshape: List[int] = field(default_factory=list)

    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    hidden_size: int = 512
    intermediate_size: int = 2048
    expert_total_num: int = 8
    expert_select_num: int = 2
    swiglu_limit: float = 0.0
    high_precision: int = 0
    tp: int = 1
    chip_num: List[int] = field(default_factory=lambda: [0])

    def __post_init__(self):
        B, S, H = self.lshape
        if not self.expert_id_shape:
            self.expert_id_shape = [B, S, self.expert_select_num]
        if not self.oshape:
            self.oshape = [B, S * self.expert_select_num, H]

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape, self.expert_id_shape]


class TestExpertMLP(BaseTestOp):
    CONFIG_CLS = ExpertMLPOpConfig

    def _init_params(self):
        if not isinstance(self.config, ExpertMLPOpConfig):
            cfg = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = ExpertMLPOpConfig.from_dict(cfg)

        torch.manual_seed(self.config.seed)

    def _maybe_cast_weight_dtype(self, t: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if cfg.dtype in ("float16", "fp16", "f16"):
            return t.half()
        if cfg.dtype in ("bf16", "bfloat16"):
            return t.bfloat16()
        return t

    def _create_weights(self):
        cfg = self.config
        base_dtype = self.get_input_dtypes()[0]

        up = (
            torch.randn(
                (cfg.expert_total_num, cfg.intermediate_size, cfg.hidden_size),
                dtype=base_dtype,
            )
            * 0.02
        )
        gate = (
            torch.randn(
                (cfg.expert_total_num, cfg.intermediate_size, cfg.hidden_size),
                dtype=base_dtype,
            )
            * 0.02
        )
        down = (
            torch.randn(
                (cfg.expert_total_num, cfg.hidden_size, cfg.intermediate_size),
                dtype=base_dtype,
            )
            * 0.02
        )

        up = self._maybe_cast_weight_dtype(up).detach()
        gate = self._maybe_cast_weight_dtype(gate).detach()
        down = self._maybe_cast_weight_dtype(down).detach()

        self.packed_up = nn.Parameter(up, requires_grad=False)
        self.packed_gate = nn.Parameter(gate, requires_grad=False)
        self.packed_down = nn.Parameter(down, requires_grad=False)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        expert_id = inputs[1]
        cfg = self.config

        if cfg.tp == 1:
            return torch.ops.rpu.expert_mlp_op(
                input_tensor,
                expert_id,
                self.packed_up,
                self.packed_gate,
                self.packed_down,
                cfg.expert_total_num,
                cfg.expert_select_num,
                cfg.swiglu_limit,
                cfg.high_precision,
            )

        outputs = []
        slice = cfg.intermediate_size // cfg.tp

        packed_up = torch.ops.rpu.split_op(self.packed_up, slice, dim=1)
        packed_gate = torch.ops.rpu.split_op(self.packed_gate, slice, dim=1)
        packed_down = torch.ops.rpu.split_op(self.packed_down, slice, dim=2)

        for tp_rank in range(cfg.tp):
            out = torch.ops.rpu.expert_mlp_op(
                input_tensor,
                expert_id,
                packed_up[tp_rank],
                packed_gate[tp_rank],
                packed_down[tp_rank],
                cfg.expert_total_num,
                cfg.expert_select_num,
                cfg.swiglu_limit,
                cfg.high_precision,
            )
            outputs.append(out)
        result = torch.ops.rpu.reduce_sum_op(outputs, cfg.tp)
        return result

    def gen_input_data(self) -> List[torch.Tensor]:
        cfg = self.config

        input_data = torch.randn(cfg.lshape, dtype=self.get_input_dtypes()[0])

        expert_id = torch.randint(
            0,
            cfg.expert_total_num,
            cfg.expert_id_shape,
            dtype=torch.int32,
        )

        return [input_data, expert_id]

    @classmethod
    def create_test_cases(cls) -> List[ExpertMLPOpConfig]:
        test_cases = [
            ExpertMLPOpConfig(
                lshape=[1, 4, 256],
                expert_id_shape=[1, 4, 2],
                oshape=[1, 4 * 2, 256],
                dtype="float16",
                input_range=1.0,
                hidden_size=256,
                intermediate_size=64,
                expert_total_num=8,
                expert_select_num=2,
                tp=1,
                chip_num=[1, 1],
            ),
            ExpertMLPOpConfig(
                lshape=[1, 4, 256],
                expert_id_shape=[1, 4, 2],
                oshape=[1, 4 * 2, 256],
                dtype="float16",
                input_range=1.0,
                hidden_size=256,
                intermediate_size=128,
                expert_total_num=8,
                expert_select_num=2,
                high_precision=1,
                tp=2,
                chip_num=[1, 2],
            ),
            ExpertMLPOpConfig(
                lshape=[1, 4, 256],
                expert_id_shape=[1, 4, 2],
                oshape=[1, 4 * 2, 256],
                dtype="bf16",
                input_range=1.0,
                hidden_size=256,
                intermediate_size=64,
                expert_total_num=8,
                expert_select_num=2,
                swiglu_limit=10.0,
                tp=1,
                chip_num=[1, 1],
            ),
            ExpertMLPOpConfig(
                lshape=[1, 4, 256],
                expert_id_shape=[1, 4, 2],
                oshape=[1, 4 * 2, 256],
                dtype="bf16",
                input_range=1.0,
                hidden_size=256,
                intermediate_size=64,
                expert_total_num=8,
                expert_select_num=2,
                swiglu_limit=10.0,
                high_precision=1,
                tp=1,
                chip_num=[1, 1],
            ),
        ]
        return test_cases
