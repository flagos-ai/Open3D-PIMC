# test_op/interleaved_rope.py
import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class InterleavedRopeConfig(BaseOpConfig):

    lshape: List[int]
    rope_section: List[int]
    dtype: str = "float16"


class TestInterleavedRope(BaseTestOp):
    CONFIG_CLS = InterleavedRopeConfig

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        input_shape = config.lshape
        self.rope_section = config.rope_section
        input_tensor = torch.randn(input_shape, dtype=torch.float16)
        input_data = [input_tensor]
        return input_data

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        output = torch.ops.rpu.interleaved_rope_op(input_tensor, self.rope_section)
        return output

    @classmethod
    def create_test_cases(cls) -> List[InterleavedRopeConfig]:
        test_cases = [
            InterleavedRopeConfig(lshape=[3, 8, 96], rope_section=[32, 32, 32]),
            InterleavedRopeConfig(lshape=[3, 8, 74], rope_section=[10, 32, 32]),
        ]

        return test_cases
