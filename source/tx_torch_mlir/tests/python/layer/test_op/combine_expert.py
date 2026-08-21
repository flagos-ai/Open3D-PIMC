import torch
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class CombineExpertOpConfig(BaseOpConfig):
    # input shape: [head_num, seq_len, head_dim]
    ishape: List[int]
    # expert weight shape [head_dim]
    wshape: List[int]
    # expert num
    expert_select_num: int = 8
    # data type
    dtype: str = "fp32"
    seed: int = 0


class TestCombineExpert(BaseTestOp):
    CONFIG_CLS = CombineExpertOpConfig

    def _create_weights(self):
        config = self.config

        weight_shape = config.wshape

        self.weight = nn.Parameter(
            torch.randn(weight_shape, dtype=self.get_weight_dtype()),
            requires_grad=False,
        )
        self.register_parameter("expert_weight", self.weight)
        self.expert_select_num = config.expert_select_num

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        return [input_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.ops.rpu.combine_expert_op(
            input_tensor, self.expert_weight, self.expert_select_num
        )

    def get_weight_dtype(self) -> torch.dtype:
        return torch.float16

    @classmethod
    def create_test_cases(cls) -> List[CombineExpertOpConfig]:
        data_type = "fp32"
        test_cases = [
            CombineExpertOpConfig(
                ishape=[1, 16, 16],
                wshape=[1, 2, 8],
                dtype=data_type,
            ),
            CombineExpertOpConfig(
                ishape=[1, 128, 512],
                wshape=[1, 16, 8],
                dtype=data_type,
            ),
        ]

        return test_cases
