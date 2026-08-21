import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class ExpOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestExp(BaseTestOp):
    CONFIG_CLS = ExpOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.exp(inputs[0])

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.empty(shape, dtype=self.get_input_dtypes()[0]).uniform_(
            -config.input_range, config.input_range
        )
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[ExpOpConfig]:
        test_cases = [ExpOpConfig(lshape=[32, 80], input_range=2)]

        return test_cases
