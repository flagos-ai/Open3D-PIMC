import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class CatOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    max_rshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0
    # 合并维度index
    dim: int = -1

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape, self.rshape]


class TestCat(BaseTestOp):
    CONFIG_CLS = CatOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.cat((inputs[0], inputs[1]), self.config.dim)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_data1 = torch.randn(config.lshape, dtype=self.get_input_dtypes()[0])
        input_data2 = torch.randn(config.rshape, dtype=self.get_input_dtypes()[0])
        # # 转换为指定数据类型
        if config.dtype in ("float16", "bf16"):
            input_data1 = input_data1.half()
            input_data2 = input_data2.half()
        elif config.dtype == "float32":
            input_data1 = input_data1.float()
            input_data2 = input_data2.float()
        else:
            input_data1 = input_data1.half()
            input_data2 = input_data2.half()
        return [input_data1, input_data2]

    @classmethod
    def create_test_cases(cls) -> List[CatOpConfig]:
        test_cases = [
            CatOpConfig(lshape=[128, 40], rshape=[128, 40], input_range=2.0, dim=0),
            CatOpConfig(
                lshape=[1, 128, 64], rshape=[1, 64, 64], input_range=1.0, dim=1
            ),
        ]

        return test_cases
