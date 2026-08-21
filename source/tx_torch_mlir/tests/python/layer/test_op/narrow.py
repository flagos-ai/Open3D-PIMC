import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import Optional, Dict, List, Callable, Type, Union


@dataclass
class NarrowOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestNarrow(BaseTestOp):
    CONFIG_CLS = NarrowOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        start = inputs[1]
        sequence_length = inputs[2]
        stride = inputs[3]
        return torch.ops.rpu.narrow_op(input_tensor, 2, start, sequence_length, stride)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_tensor = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        length = torch.ones((1), dtype=torch.int64) * 64
        start = torch.zeros((1), dtype=torch.int64)
        stride = torch.ones((1), dtype=torch.int64)
        return [input_tensor, start, length, stride]

    @classmethod
    def create_test_cases(cls) -> List[NarrowOpConfig]:
        test_cases = [
            NarrowOpConfig(lshape=[1, 32, 128], oshape=[1, 32, 128], input_range=1.0)
        ]
        return test_cases
