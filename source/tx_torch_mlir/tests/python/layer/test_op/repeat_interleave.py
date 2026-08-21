import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


def repeat_interleave_with_cat(x, repeats=2, dim=2):
    batch_size, sequence_length, _, head_dim = x.shape
    x_l = [x for i in range(repeats)]
    x = torch.cat(x_l, dim + 1)
    return x.reshape(batch_size, sequence_length, -1, head_dim)


@dataclass
class RepeatOpConfig(BaseOpConfig):
    lshape: List[int]
    oshape: List[int] = field(default_factory=list)
    repeats: int = 1
    dim: int = 1
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestRepeatInterleave(BaseTestOp):
    CONFIG_CLS = RepeatOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.ops.rpu.repeat_interleave_op(
            input_tensor, self.config.repeats, self.config.dim
        )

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
    def create_test_cases(cls) -> List[RepeatOpConfig]:
        test_cases = [
            RepeatOpConfig(
                lshape=[1, 4096, 1, 4096],
                # dst_shape=[3, -1, 64],
                oshape=[1, 4096, 4, 4096],
                repeats=8,
                dim=2,
                input_range=2.0,
            ),
            #     lshape=[1536, 64],
            #     dst_shape=[3, 512, 64],
            #     oshape=[3, 512, 64],
            #     # has_bias=False,
            # )
        ]

        return test_cases
