import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List


@dataclass
class SubOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int] = None
    oshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestSub(BaseTestOp):
    CONFIG_CLS = SubOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor1 = inputs[0]
        input_tensor2 = inputs[1]
        return torch.sub(input_tensor1, input_tensor2)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        if not config.rshape:
            input_data2 = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        else:
            input_data2 = torch.randn(config.rshape, dtype=self.get_input_dtypes()[0])
        return [input_data, input_data2]

    @classmethod
    def create_test_cases(cls) -> List[SubOpConfig]:
        test_cases = [
            SubOpConfig(lshape=[1, 32, 64], oshape=[1, 32, 64]),
            SubOpConfig(
                lshape=[1, 16384, 1024],
                oshape=[1, 16384, 1024],
                dtype="float32",
            ),
            SubOpConfig(
                lshape=[3, 16, 32],
                oshape=[3, 16, 32],
                dtype="bf16",
            ),
            SubOpConfig(
                lshape=[1, 16, 512, 1],
                rshape=[1, 16, 1, 512],
                oshape=[1, 16, 512, 512],
                dtype="bf16",
            ),
            SubOpConfig(
                lshape=[1, 16, 1, 512],
                rshape=[1, 16, 512, 1],
                oshape=[1, 16, 512, 512],
                dtype="bf16",
            ),
        ]
        return test_cases
