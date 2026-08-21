import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class LinearOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    max_rshape: List[int] = field(default_factory=list)
    dtype: str = "bf16"
    has_bias: bool = False
    seed: int = 0
    input_range: float = 1.0

    def __post_init__(self):
        if not self.oshape:
            self.oshape = self.lshape[:-1] + [self.rshape[-1]]
        if not self.max_lshape:
            self.max_lshape = self.lshape.copy()
        if not self.max_rshape:
            self.max_rshape = self.rshape.copy()

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestLinear(BaseTestOp):
    CONFIG_CLS = LinearOpConfig

    def _create_weights(self):
        config = self.config

        weight_shape = [config.rshape[1], config.rshape[0]]

        self.weight = nn.Parameter(
            torch.randn(weight_shape, dtype=self.get_input_dtypes()[0]),
            requires_grad=False,
        )

        self.register_parameter("weight", self.weight)

        if config.has_bias:
            self.bias = nn.Parameter(
                torch.randn(config.rshape[1], dtype=self.get_input_dtypes()[0]),
                requires_grad=False,
            )
            self.register_parameter("bias", self.bias)
        else:
            self.bias = None

    #     # 创建递增权重：0,1,2,3,4,5,...
    #     increment_weights = torch.arange(0, total_elements, dtype=torch.float16).reshape(weight_shape)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return F.linear(input_tensor, self.weight, self.bias)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        # # 转换为指定数据类型，开启后会导致BF16失效
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[LinearOpConfig]:
        test_cases = [
            LinearOpConfig(
                lshape=[1, 32, 64], rshape=[64, 128], has_bias=False, input_range=2.0
            ),
            LinearOpConfig(
                lshape=[1, 16384, 1024],
                rshape=[1024, 4096],
                has_bias=False,
                input_range=1.0,
            ),
            LinearOpConfig(
                lshape=[32, 128], rshape=[128, 256], has_bias=True, input_range=1.0
            ),
        ]

        # # 添加一些随机测试用例

        #             lshape=[batch, seq_len, in_features],
        #             rshape=[in_features, out_features],
        #         )
        #     )

        return test_cases
