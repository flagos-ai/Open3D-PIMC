import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class ArgmaxOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    dim: int = 0
    keepdim: bool = False

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestArgmax(BaseTestOp):
    CONFIG_CLS = ArgmaxOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.argmax(
            input_tensor, dim=self.config.dim, keepdim=self.config.keepdim
        )

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[ArgmaxOpConfig]:
        test_cases = [
            ArgmaxOpConfig(
                lshape=[2, 3],
                oshape=[3],
                dim=0,
            ),
            ArgmaxOpConfig(
                lshape=[2, 3, 4],
                oshape=[2, 1, 4],
                dim=1,
                keepdim=True,
            ),
        ]

        return test_cases
