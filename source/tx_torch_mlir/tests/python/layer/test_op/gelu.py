import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class GeluOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    # max_lshape: List[int] = field(default_factory=list)
    # max_rshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestGelu(BaseTestOp):
    CONFIG_CLS = GeluOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.nn.functional.gelu(input_tensor)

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
    def create_test_cases(cls) -> List[GeluOpConfig]:
        test_cases = [
            GeluOpConfig(
                lshape=[16, 128],
                oshape=[16, 128],
            ),
            GeluOpConfig(
                lshape=[1, 32, 64],
                oshape=[1, 32, 64],
            ),
        ]

        # # 添加一些随机测试用例

        #             lshape=[batch, seq_len, in_features],
        #             rshape=[in_features, out_features],
        #         )
        #     )

        return test_cases
