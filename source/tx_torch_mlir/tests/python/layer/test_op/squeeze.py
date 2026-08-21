import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Optional, Tuple, Union


@dataclass
class SqueezeOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0
    # 指定消除维度index
    dim: Optional[Union[int, Tuple[int, ...]]] = None

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestSqueeze(BaseTestOp):
    CONFIG_CLS = SqueezeOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if self.config.dim == None:
            return torch.squeeze(inputs[0])
        return torch.squeeze(inputs[0], self.config.dim)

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
    def create_test_cases(cls) -> List[SqueezeOpConfig]:
        test_cases = [
            SqueezeOpConfig(lshape=[32, 1, 512], input_range=2.0),
            SqueezeOpConfig(lshape=[1, 32, 1, 1024], input_range=1.0, dim=2),
        ]

        return test_cases
