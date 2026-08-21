import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class MatmulOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    max_rshape: List[int] = field(default_factory=list)
    dtype: str = "bf16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape, self.rshape]


class TestMatmul(BaseTestOp):
    CONFIG_CLS = MatmulOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(inputs[0].to(torch.float32), inputs[1].to(torch.float32))

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_data0 = torch.randn(config.lshape, dtype=self.get_input_dtypes()[0])
        input_data1 = torch.randn(config.rshape, dtype=self.get_input_dtypes()[0])
        # # # 转换为指定数据类型
        return [input_data0, input_data1]

    @classmethod
    def create_test_cases(cls) -> List[MatmulOpConfig]:
        test_cases = [
            MatmulOpConfig(
                lshape=[32, 64, 128],
                rshape=[128, 512],
                input_range=2.0,
            ),
            MatmulOpConfig(
                lshape=[8, 512, 512],
                rshape=[8, 512, 128],
                input_range=1.0,
            ),
            MatmulOpConfig(
                lshape=[2, 512],
                rshape=[512, 128],
                input_range=1.0,
            ),
            #     lshape=[1, 512],
            #     rshape=[512,128],
            # )
        ]

        return test_cases
