import torch
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class Dsv4InterleavedRopeOpConfig(BaseOpConfig):
    # input shape: [batch_size, head_num, seq_len, hidden_dim]
    ishape: List[int]
    # rope head dim
    rope_head_dim: int = 64
    # data type
    dtype: str = "float32"
    seed: int = 0


class TestDsv4InterleavedRope(BaseTestOp):
    CONFIG_CLS = Dsv4InterleavedRopeOpConfig

    def _create_weights(self):
        self.rope_head_dim = self.config.rope_head_dim

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        batch, head_num, seq_len, hidden_dim = config.ishape
        rope_head_dim = config.rope_head_dim
        input_tensor = torch.randn(
            (batch, head_num, seq_len, hidden_dim), dtype=self.get_input_dtypes()[0]
        )
        cos = torch.randn((seq_len, rope_head_dim // 2), dtype=torch.float32)
        sin = torch.randn((seq_len, rope_head_dim // 2), dtype=torch.float32)
        return [input_tensor, cos, sin]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        cos = inputs[1]
        sin = inputs[2]
        return torch.ops.rpu.dsv4_interleaved_rope_op(
            input_tensor, cos, sin, self.rope_head_dim
        )

    @classmethod
    def create_test_cases(cls) -> List[Dsv4InterleavedRopeOpConfig]:
        test_cases = [
            Dsv4InterleavedRopeOpConfig(
                ishape=[1, 8, 4, 512],
                rope_head_dim=64,
                dtype="float32",
            ),
            Dsv4InterleavedRopeOpConfig(
                ishape=[1, 1, 4, 128],
                rope_head_dim=64,
                dtype="bf16",
            ),
            Dsv4InterleavedRopeOpConfig(
                ishape=[2, 8, 16, 512],
                rope_head_dim=64,
                dtype="float32",
            ),
        ]
        return test_cases
