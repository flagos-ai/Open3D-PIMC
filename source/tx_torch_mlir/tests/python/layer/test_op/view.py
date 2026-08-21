import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class ViewOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0
    shape: List[int] = field(default_factory=list)

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestView(BaseTestOp):
    CONFIG_CLS = ViewOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return inputs[0].view(self.config.shape)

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
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[ViewOpConfig]:
        test_cases = [
            ViewOpConfig(lshape=[691, 160], input_range=2.0, shape=[-1, 40]),
            ViewOpConfig(lshape=[64, 1176], input_range=1.0, shape=[64, 3, 2, 14, 14]),
            ViewOpConfig(lshape=[64, 384], input_range=1.0, shape=[64, 3, 16, -1]),
            ViewOpConfig(lshape=[64, 128, 1, 1, 1], input_range=1.0, shape=[-1, 128]),
        ]

        return test_cases
