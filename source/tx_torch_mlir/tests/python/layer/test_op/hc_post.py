import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class HcPostConfig(BaseOpConfig):
    x_shape: List[int]
    residual_shape: List[int]
    post_shape: List[int]
    comb_shape: List[int]

    # data type
    dtype: str = "float16"
    seed: int = 0


class TestHcPost(BaseTestOp):
    CONFIG_CLS = HcPostConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        x = inputs[0]
        residual = inputs[1]
        post = inputs[2]
        comb = inputs[3]

        return torch.ops.rpu.hc_post_op(x, residual, post, comb)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        dtype = self.get_input_dtypes()[0]

        x = torch.randn(config.x_shape, dtype=dtype)
        residual = torch.randn(config.residual_shape, dtype=dtype)
        post = torch.randn(config.post_shape, dtype=torch.float32)
        comb = torch.randn(config.comb_shape, dtype=torch.float32)

        return [x, residual, post, comb]

    @classmethod
    def create_test_cases(cls) -> List[HcPostConfig]:
        test_cases = [
            HcPostConfig(
                x_shape=[1, 1, 4096],
                residual_shape=[1, 1, 4, 4096],
                post_shape=[1, 1, 4],
                comb_shape=[1, 1, 4, 4],
                dtype="bf16",
            ),
        ]

        return test_cases
