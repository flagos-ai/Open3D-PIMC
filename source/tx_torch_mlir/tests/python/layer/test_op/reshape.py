import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class ReshapeOpConfig(BaseOpConfig):
    lshape: List[int]
    # 目标形状 [in_features, out_features]
    dst_shape: List[int]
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


class TestReshape(BaseTestOp):
    CONFIG_CLS = ReshapeOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.ops.rpu.reshape_op(input_tensor, self.config.dst_shape)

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
    def create_test_cases(cls) -> List[ReshapeOpConfig]:
        test_cases = [
            ReshapeOpConfig(
                lshape=[1536, 64],
                dst_shape=[3, -1, 64],
                oshape=[3, 512, 64],
                input_range=2.0,
            ),
            ReshapeOpConfig(
                lshape=[1536, 64],
                dst_shape=[3, 512, 64],
                oshape=[3, 512, 64],
                input_range=1.0,
            ),
        ]

        return test_cases
