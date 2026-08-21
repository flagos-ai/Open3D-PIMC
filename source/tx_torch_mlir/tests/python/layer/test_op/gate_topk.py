import torch
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class GateTopKOpConfig(BaseOpConfig):
    # input shape: [head_num, seq_len, head_dim]
    ishape: List[int]
    wshape: List[int]
    # data type
    dtype: str = "bf16"
    seed: int = 0
    n_groups: int = 8
    topk_groups: int = 4
    topk: int = 8
    route_scale: float = 2.5


class TestGateTopK(BaseTestOp):
    CONFIG_CLS = GateTopKOpConfig

    def _create_weights(self):
        config = self.config

        weight_shape = config.wshape

        self.bias = nn.Parameter(
            torch.randn(weight_shape, dtype=self.get_weight_dtype()),
            requires_grad=False,
        )
        self.register_parameter("bias", self.bias)

        self.n_groups = config.n_groups
        self.topk_groups = config.topk_groups
        self.topk = config.topk
        self.route_scale = config.route_scale

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape

        scores = torch.randn(shape, dtype=self.get_input_dtypes()[0])

        return [scores]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        scores = inputs[0]
        return torch.ops.rpu.gate_topk_op(
            scores,
            self.bias,
            self.n_groups,
            self.topk_groups,
            self.topk,
            self.route_scale,
        )

    def get_weight_dtype(self) -> torch.dtype:
        return torch.float32

    @classmethod
    def create_test_cases(cls) -> List[GateTopKOpConfig]:
        data_type = "bf16"
        num_expert = 256
        n_groups = 8
        topk_groups = 4
        topk = 8
        route_scale = 2.5

        test_cases = [
            GateTopKOpConfig(
                ishape=[1, 1, num_expert],
                wshape=[num_expert],
                dtype=data_type,
                n_groups=n_groups,
                topk_groups=topk_groups,
                topk=topk,
                route_scale=route_scale,
            ),
            GateTopKOpConfig(
                ishape=[1, 128, num_expert],
                wshape=[num_expert],
                dtype=data_type,
                n_groups=n_groups,
                topk_groups=topk_groups,
                topk=topk,
                route_scale=route_scale,
            ),
            GateTopKOpConfig(
                ishape=[16, 1, num_expert],
                wshape=[num_expert],
                dtype=data_type,
                n_groups=n_groups,
                topk_groups=topk_groups,
                topk=topk,
                route_scale=route_scale,
            ),
        ]

        return test_cases
