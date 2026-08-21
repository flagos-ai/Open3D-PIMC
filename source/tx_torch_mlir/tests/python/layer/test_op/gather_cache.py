import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class GatherCacheOpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int]
    dtype: str = "int64"
    axis: int = 0


class TestGatherCache(BaseTestOp):
    CONFIG_CLS = GatherCacheOpConfig

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        lshape = config.lshape
        rshape = config.rshape
        self.axis = config.axis
        # input_tensor
        if len(lshape) == 3:
            input_tensor = torch.randn(lshape[0], lshape[1], lshape[2])
        elif len(lshape) == 2:
            input_tensor = torch.randn(lshape[0], lshape[1])
        indices_shape = rshape
        indices_tensor = torch.randint(0, input_tensor.shape[self.axis], indices_shape)
        input_data = [input_tensor, indices_tensor]
        return input_data

    def get_weight_dtype(self) -> torch.dtype:
        return torch.bfloat16

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        indices_tensor = inputs[1]
        return torch.ops.rpu.gather_cache_op(input_tensor, indices_tensor, self.axis)

    @classmethod
    def create_test_cases(cls) -> List[GatherCacheOpConfig]:
        test_cases = [
            GatherCacheOpConfig(lshape=[3, 5], rshape=[4], axis=0),
            GatherCacheOpConfig(lshape=[23, 64], rshape=[15], axis=0),
            GatherCacheOpConfig(lshape=[1, 128, 32], rshape=[5], axis=1),
        ]

        return test_cases
