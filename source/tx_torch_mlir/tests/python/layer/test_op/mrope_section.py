import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class MropeSectionOpConfig(BaseOpConfig):
    # input 形状
    src_shape: List[int]

    rope_section: List[int]

    oshape: List[int] = field(default_factory=list)

    dtype: str = "bf16"
    seed: int = 0
    input_range: float = 1.0

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.src_shape]


class TestMropeSection(BaseTestOp):
    CONFIG_CLS = MropeSectionOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        src = inputs[0]

        out = torch.ops.rpu.mrope_section_op(src, self.rope_section)
        return out

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        src_shape = config.src_shape
        self.rope_section = self.config.rope_section

        src_states = (
            torch.empty(src_shape).uniform_(-1.0, 1.0).to(self.get_input_dtypes()[0])
        )

        return [src_states]

    @classmethod
    def create_test_cases(cls) -> List[MropeSectionOpConfig]:
        test_cases = [
            MropeSectionOpConfig(
                src_shape=[3, 3602, 128],
                oshape=[3602, 128],
                rope_section=[16, 24, 24, 16, 24, 24],
            ),
            MropeSectionOpConfig(
                src_shape=[3, 8192, 64],
                oshape=[8192, 64],
                rope_section=[8, 12, 12, 8, 12, 12],
            ),
        ]
        return test_cases
