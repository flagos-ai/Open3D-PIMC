import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class ViewDtypeOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    out_dtype: str = "float32"
    seed: int = 0
    input_range: float = 1.0
    shape: List[int] = field(default_factory=list)

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestViewDtype(BaseTestOp):
    CONFIG_CLS = ViewDtypeOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return inputs[0].view(self.out_dtype)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_type = self.get_input_dtypes()[0]
        self.out_dtype = self.get_output_dtypes()
        input_data = torch.randn(shape, dtype=input_type)
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[ViewDtypeOpConfig]:
        test_cases = [
            ViewDtypeOpConfig(
                lshape=[691, 160], input_range=2.0, dtype="float16", out_dtype="float32"
            ),
            ViewDtypeOpConfig(
                lshape=[64, 1176],
                input_range=1.0,
                dtype="bfloat16",
                out_dtype="float32",
            ),
            # f32 -> bf16 or float16 : cmodel cosin similarity comparison result overflow
            #     lshape=[64, 384],
            #     out_dtype="bf16",
            # )
        ]

        return test_cases
