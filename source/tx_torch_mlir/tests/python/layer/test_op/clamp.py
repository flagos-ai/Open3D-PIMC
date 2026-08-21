import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict, fields


@dataclass
class ClampOpConfig(BaseOpConfig):
    ishape: List[int]
    dtype: str = "int"
    minval: int = -1
    maxval: int = -1
    seed: int = 0


class TestClamp(BaseTestOp):
    CONFIG_CLS = ClampOpConfig

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
        input_data = torch.randint(-5, 5, shape, dtype=self.get_input_dtypes()[0])
        if config.dtype == "float16" or config.dtype == "bf16":
            input_data = input_data.half()
        elif config.dtype == "float32":
            input_data = input_data.float()
        elif config.dtype == "int":
            input_data = input_data.int()
        else:
            input_data = input_data.half()
        return [input_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        minval = self.config.minval
        maxval = self.config.maxval
        input_tensor = inputs[0]
        if minval != -1 and maxval == -1:
            return input_tensor.clamp(min=minval)
        elif minval == -1 and maxval != -1:
            return input_tensor.clamp(max=maxval)
        elif minval != -1 and maxval != -1:
            return input_tensor.clamp(min=minval, max=maxval)
        else:
            return input_tensor.clamp()

    @classmethod
    def create_test_cases(cls) -> List[ClampOpConfig]:
        test_cases = [
            ClampOpConfig(ishape=[2, 4, 6, 8], minval=1),
            ClampOpConfig(ishape=[2, 4, 6, 8], maxval=2),
            ClampOpConfig(ishape=[2, 4, 6, 8], minval=1, maxval=2),
            # one of 'min' or 'max' must not be None
            #  ishape = [2, 4, 6, 8]
            #  )
        ]

        return test_cases
