import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from torch.nn.init import trunc_normal_


@dataclass
class MatrixInvOpConfig(BaseOpConfig):
    lshape: List[int]

    # rshape: List[int]
    oshape: List[int] = field(default_factory=list)

    dtype: str = "float16"

    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestMatrixInv(BaseTestOp):
    CONFIG_CLS = MatrixInvOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        output = torch.ops.rpu.matrix_inv_op(input_tensor)
        return output

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape

        input_data = torch.empty(shape, dtype=self.get_input_dtypes()[0])
        trunc_normal_(
            input_data, mean=0, std=1, a=-1 * config.input_range, b=config.input_range
        )

        # # 转换为指定数据类型
        if config.dtype in ("float16", "bf16"):
            input_data = input_data.half()
        elif config.dtype == "float32":
            input_data = input_data.float()
        else:
            input_data = input_data.half()
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[MatrixInvOpConfig]:
        test_cases = [
            MatrixInvOpConfig(
                lshape=[1, 32, 32, 32], oshape=[1, 32, 32, 32], input_range=0.1
            ),
            MatrixInvOpConfig(
                lshape=[1, 32, 128, 128], oshape=[1, 32, 128, 128], input_range=0.1
            ),
        ]

        return test_cases
