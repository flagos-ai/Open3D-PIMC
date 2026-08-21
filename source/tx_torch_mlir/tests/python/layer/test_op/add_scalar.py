import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class AddScalarOpConfig(BaseOpConfig):
    lshape: List[int]
    rvalue: float
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestAddScalar(BaseTestOp):
    CONFIG_CLS = AddScalarOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.add.Scalar(inputs[0], self.scalar)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        self.scalar = self.config.rvalue
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[AddScalarOpConfig]:
        test_cases = [
            AddScalarOpConfig(lshape=[32, 64], rvalue=0.5),
            AddScalarOpConfig(lshape=[4096, 1024], rvalue=2.2),
        ]

        return test_cases
