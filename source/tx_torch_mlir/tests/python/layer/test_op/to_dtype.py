import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class ToDtypeOpConfig(BaseOpConfig):
    lshape: List[int]
    # input_type: str = "float32"
    dtype: str = "float32"
    out_dtype: str = "bfloat16"
    seed: int = 0
    input_range: float = 1.0


class TestToDtype(BaseTestOp):
    CONFIG_CLS = ToDtypeOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.to.dtype(inputs[0], self.out_dtype)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_type = self.get_input_dtypes()[0]
        self.out_dtype = self.get_output_dtypes()
        input_data = torch.randn(shape, dtype=input_type)
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[ToDtypeOpConfig]:
        test_cases = [
            ToDtypeOpConfig(lshape=[32, 64], dtype="float32", out_dtype="bfloat16"),
            ToDtypeOpConfig(lshape=[32, 64], dtype="bfloat16", out_dtype="float32"),
            ToDtypeOpConfig(lshape=[32, 64], dtype="float16", out_dtype="float32"),
            ToDtypeOpConfig(lshape=[32, 64], dtype="float32", out_dtype="float16"),
            ToDtypeOpConfig(lshape=[32, 64], dtype="float32", out_dtype="int32"),
        ]

        return test_cases
