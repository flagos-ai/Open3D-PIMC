import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
import math
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class VisionAttnFwdConfig(BaseOpConfig):
    q_shape: List[int]

    k_shape: List[int]

    v_shape: List[int]

    seqlen: List[int]

    seqlenNum: List[int]

    oshape: List[int] = field(default_factory=list)

    dtype: str = "bf16"
    seed: int = 0
    input_range: float = 1.0

    #         # 自动计算输出形状
    @property
    def num_inputs(self) -> int:
        return 5

    def get_input_shapes(self) -> List[List[int]]:
        return [self.q_shape, self.k_shape, self.v_shape]


class TestVisionAttnFwd(BaseTestOp):
    CONFIG_CLS = VisionAttnFwdConfig

    def _create_weights(self):
        config = self.config

        self.scale_value = 1 / math.sqrt(self.config.q_shape[-1])

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        query_states = inputs[0]
        key_states = inputs[1]
        value_states = inputs[2]
        seqlen = inputs[3]
        seqlenNum = inputs[4]

        out = torch.ops.rpu.vision_attn_fwd_op(
            query_states, key_states, value_states, seqlen, seqlenNum, self.scale_value
        )
        return out

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        q_shape = config.q_shape
        k_shape = config.k_shape
        v_shape = config.v_shape
        seqlen = config.seqlen
        seqlenNum = config.seqlenNum

        query_states = (
            torch.empty(q_shape).uniform_(-1.0, 1.0).to(self.get_input_dtypes()[0])
        )
        key_states = (
            torch.empty(k_shape).uniform_(-1.0, 1.0).to(self.get_input_dtypes()[0])
        )
        value_states = (
            torch.empty(v_shape).uniform_(-1.0, 1.0).to(self.get_input_dtypes()[0])
        )

        seqlen = torch.tensor(seqlen, dtype=torch.int64)
        seqlenNum = torch.tensor(seqlenNum, dtype=torch.int64)
        scale_value = 1 / math.sqrt(q_shape[-1])
        return [query_states, key_states, value_states, seqlen, seqlenNum]

    @classmethod
    def create_test_cases(cls) -> List[VisionAttnFwdConfig]:
        test_cases = [
            VisionAttnFwdConfig(
                q_shape=[1, 8, 128, 80],
                k_shape=[1, 8, 128, 80],
                v_shape=[1, 8, 128, 80],
                oshape=[1, 8, 128, 80],
                seqlen=[32, 96],
                seqlenNum=[2],
            ),
            VisionAttnFwdConfig(
                q_shape=[1, 16, 1024, 80],
                k_shape=[1, 16, 1024, 80],
                v_shape=[1, 16, 1024, 80],
                oshape=[1, 16, 1024, 80],
                seqlen=[64, 88, 256, 512, 39, 65],
                seqlenNum=[6],
            ),
            VisionAttnFwdConfig(
                q_shape=[1, 16, 1024, 80],
                k_shape=[1, 16, 1024, 80],
                v_shape=[1, 16, 1024, 80],
                oshape=[1, 16, 1024, 80],
                seqlen=[1024],
                seqlenNum=[1],
            ),
        ]
        return test_cases
