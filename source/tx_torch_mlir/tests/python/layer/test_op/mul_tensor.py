import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class MulTensorOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    max_rshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    def __post_init__(self):
        if not self.oshape:
            self.oshape = self.lshape
        if not self.max_lshape:
            self.max_lshape = self.lshape.copy()
        if not self.max_rshape:
            self.max_rshape = self.rshape.copy()

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestMulTensor(BaseTestOp):
    CONFIG_CLS = MulTensorOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.mul(inputs[0], inputs[1])

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        # # 转换为指定数据类型
        if config.dtype in ("float16", "bf16"):
            input_data = input_data.half()
        elif config.dtype == "float32":
            input_data = input_data.float()
        else:
            input_data = input_data.half()
        input_data1 = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        if config.dtype in ("float16", "bf16"):
            input_data1 = input_data1.half()
        elif config.dtype == "float32":
            input_data1 = input_data1.float()
        else:
            input_data1 = input_data1.half()
        return [input_data, input_data1]

    @classmethod
    def create_test_cases(cls) -> List[MulTensorOpConfig]:
        test_cases = [
            MulTensorOpConfig(lshape=[32, 64], rshape=[32, 64], input_range=2.0),
            MulTensorOpConfig(
                lshape=[4096, 1024], rshape=[4096, 1024], input_range=1.0
            ),
        ]

        return test_cases
