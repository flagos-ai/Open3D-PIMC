import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class SoftplusOpConfig(BaseOpConfig):
    ishape: List[int]
    beta: int
    threshold: int
    dtype: str = "float16"
    seed: int = 0


class TestSoftplus(BaseTestOp):
    CONFIG_CLS = SoftplusOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.nn.functional.softplus(
            input_tensor, self.config.beta, self.config.threshold
        )

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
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
    def create_test_cases(cls) -> List[SoftplusOpConfig]:
        test_cases = [
            SoftplusOpConfig(ishape=[32, 128], beta=1, threshold=20),
            SoftplusOpConfig(ishape=[1, 4, 32, 128], beta=1, threshold=20),
            #  Error occurred during accuracy test execution
            #  Input layout_str = "NTensor" / Output layout_str = "Tensor"
            #  ishape = [2, 4, 32, 128],
            #  dim_list = [0, 1]
            #  )
        ]

        return test_cases
