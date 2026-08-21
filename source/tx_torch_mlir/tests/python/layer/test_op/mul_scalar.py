import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class MulScalarOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: float
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestMulScalar(BaseTestOp):
    CONFIG_CLS = MulScalarOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.mul.Scalar(inputs[0], self.scalar)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        self.scalar = self.config.rshape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        # # 转换为指定数据类型
        if config.dtype in ("float16", "bf16"):
            input_data = input_data.half()
        elif config.dtype == "float32":
            input_data = input_data.float()
        else:
            input_data = input_data.half()
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[MulScalarOpConfig]:
        test_cases = [
            MulScalarOpConfig(lshape=[32, 64], rshape=0.5, input_range=2.0),
            MulScalarOpConfig(lshape=[4096, 1024], rshape=2.2, input_range=1.0),
        ]

        return test_cases
