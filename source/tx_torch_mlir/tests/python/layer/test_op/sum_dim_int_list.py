import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict, fields


@dataclass
class SumDimIntListOpConfig(BaseOpConfig):
    ishape: List[int]
    dim_list: List[int]
    dtype: str = "float16"
    keep_dim: bool = False
    seed: int = 0


class TestSumDimIntList(BaseTestOp):
    CONFIG_CLS = SumDimIntListOpConfig

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        if config.dtype == "float16" or config.dtype == "bf16":
            input_data = input_data.half()
        elif config.dtype == "float32":
            input_data = input_data.float()
        else:
            input_data = input_data.half()
        return [input_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.sum(input_tensor, self.config.dim_list, self.config.keep_dim)

    @classmethod
    def create_test_cases(cls) -> List[SumDimIntListOpConfig]:
        test_cases = [
            SumDimIntListOpConfig(
                ishape=[2, 4, 32, 128],
                dim_list=[1],
            ),
            SumDimIntListOpConfig(ishape=[2, 4, 32, 128], dim_list=[1], keep_dim=True),
            #  Error occurred during accuracy test execution
            #  Input layout_str = "NTensor" / Output layout_str = "Tensor"
            #  ishape = [2, 4, 32, 128],
            #  dim_list = [0, 1]
            #  )
        ]

        return test_cases
