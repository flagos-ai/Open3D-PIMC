import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class CumsumOpConfig(BaseOpConfig):
    ishape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_ishape: List[int] = field(default_factory=list)
    dim: int = -1
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    def __post_init__(self):
        if not self.oshape:
            self.oshape = self.ishape
        if not self.max_ishape:
            self.max_ishape = self.ishape.copy()

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.ishape]


class TestCumsum(BaseTestOp):
    CONFIG_CLS = CumsumOpConfig

    def _create_weights(self):
        config = self.config

        self.dim = config.dim

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(inputs[0], self.dim)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[CumsumOpConfig]:
        test_cases = [
            CumsumOpConfig(ishape=[1, 32, 1, 64], dim=-1),
            CumsumOpConfig(ishape=[8, 64], dim=1),
        ]

        return test_cases
