import torch
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class ReduceMeanOpConfig(BaseOpConfig):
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


class TestReduceMean(BaseTestOp):
    CONFIG_CLS = ReduceMeanOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.ops.rpu.reduce_avg_op(inputs[0], 2)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.empty(shape, dtype=self.get_input_dtypes()[0]).uniform_(
            1e-5, config.input_range
        )
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[ReduceMeanOpConfig]:
        test_cases = [ReduceMeanOpConfig(lshape=[1, 2, 4], input_range=1.0)]

        return test_cases
