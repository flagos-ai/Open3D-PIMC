import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class AllReduceOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    max_rshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    has_bias: bool = False
    seed: int = 0
    input_range: float = 1.0
    # tp个数
    tp: int = 1
    # x,y方向chip数
    chip_num: list[int] = field(default_factory=list)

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


class TestAllReduce(BaseTestOp):
    CONFIG_CLS = AllReduceOpConfig

    def _create_weights(self):
        config = self.config

        weight_shape = [config.rshape[1], config.rshape[0]]

        self.slice = config.rshape[1] // config.tp
        self.tp = config.tp
        self.weight = nn.Parameter(
            torch.randn(weight_shape, dtype=self.get_input_dtypes()[0]),
            requires_grad=False,
        )

        if config.dtype in ("float16", "bf16"):
            self.weight.data = self.weight.data.half()

        self.register_parameter("weight", self.weight)

        if config.has_bias:
            self.bias = nn.Parameter(
                torch.randn(config.rshape[1], dtype=self.get_input_dtypes()[0]),
                requires_grad=False,
            )
            if config.dtype in ("float16", "bf16"):
                self.bias.data = self.bias.data.half()
            self.register_parameter("bias", self.bias)
        else:
            self.bias = None

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        proj_slices = torch.ops.rpu.split_op(self.weight, self.slice, dim=0)
        out_proj = [F.linear(input_tensor, proj_slices[i]) for i in range(self.tp)]
        output = torch.ops.rpu.reduce_sum_op(out_proj, self.tp)
        return output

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
    def create_test_cases(cls) -> List[AllReduceOpConfig]:
        test_cases = [
            AllReduceOpConfig(
                lshape=[2, 32],
                rshape=[32, 16],
                has_bias=False,
                input_range=2.0,
                tp=2,
                chip_num=[1, 2],
            ),
            AllReduceOpConfig(
                lshape=[1, 16384, 1024],
                rshape=[1024, 4096],
                has_bias=False,
                input_range=1.0,
                tp=4,
                chip_num=[2, 2],
            ),
        ]

        return test_cases
