import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class ConstantPadNdOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    # pad 形状
    pad_array: List[int] = field(default_factory=list)
    # pad 形状
    pad_val: float = 0.0
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestConstantPadNd(BaseTestOp):
    CONFIG_CLS = ConstantPadNdOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.nn.functional.pad(
            input=input_tensor, pad=self.pad_array, value=0.0
        )

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        self.pad_array = config.pad_array
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[ConstantPadNdOpConfig]:
        test_cases = [
            ConstantPadNdOpConfig(
                lshape=[1, 8, 4, 128], oshape=[1, 8, 4, 129], pad_array=(0, 1)
            ),
            ConstantPadNdOpConfig(
                lshape=[1, 8, 40, 128], oshape=[1, 8, 42, 128], pad_array=(0, 0, 0, 2)
            ),
        ]

        return test_cases
