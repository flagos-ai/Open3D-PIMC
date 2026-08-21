import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class SetKvOpConfig(BaseOpConfig):
    input_shape: List[int]
    update_shape: List[int]
    oshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0
    is_random_indice: int = 1
    batch_num: int = 1
    new_mode: bool = False

    @property
    def num_inputs(self) -> int:
        return 4

    def get_input_shapes(self) -> List[List[int]]:
        return [self.input_shape, self.update_shape]


class TestSetKv(BaseTestOp):
    CONFIG_CLS = SetKvOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        kv_cache = inputs[0]
        kv_states = inputs[1]
        indice = inputs[2]
        q_lens = inputs[3]
        out = torch.ops.rpu.set_paged_kv_op(kv_cache, kv_states, indice, q_lens)
        return out

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config

        if config.new_mode:
            input_cache = torch.zeros(config.input_shape, dtype=torch.bfloat16)
        else:
            input_cache = torch.zeros(
                config.input_shape, dtype=self.get_input_dtypes()[0]
            )

        if len(config.update_shape) == 4:
            # update_shape = [1, head_num, T, head_dim]
            batch_sum_seq_len = config.update_shape[2]
        elif len(config.update_shape) == 3:
            # update_shape = [1, T, head_dim]
            batch_sum_seq_len = config.update_shape[1]
        else:
            raise ValueError(
                f"Unsupported update_shape rank: {len(config.update_shape)}"
            )

        if not config.is_random_indice:
            indice_data = torch.arange(
                256, 256 + batch_sum_seq_len, 1, dtype=torch.int64
            ).unsqueeze(0)
        else:
            start, end = 256, 256 + batch_sum_seq_len
            indice_data = torch.randperm(end - start, device="cpu") + start
            indice_data = indice_data.to(torch.int64).unsqueeze(0)

        # 若需 GPU: indices = indices.to('cuda')
        if config.new_mode:
            input_data = torch.randn(config.update_shape, dtype=torch.float)
        else:
            input_data = torch.randn(
                config.update_shape, dtype=self.get_input_dtypes()[0]
            )

        q_lens = torch.tensor([batch_sum_seq_len], dtype=torch.int64).unsqueeze(1)

        return [input_cache, input_data, indice_data, q_lens]

    @classmethod
    def create_test_cases(cls) -> List[SetKvOpConfig]:
        test_cases = [
            SetKvOpConfig(
                input_shape=[17, 8, 256, 128],
                update_shape=[1, 8, 4096, 128],
                oshape=[17, 8, 256, 128],
                batch_num=1,
                input_range=1.0,
                is_random_indice=1,
            ),
            SetKvOpConfig(
                input_shape=[840, 64, 512],
                update_shape=[1, 257, 2048],
                batch_num=1,
                input_range=1.0,
                is_random_indice=1,
                new_mode=True,
            ),
            SetKvOpConfig(
                input_shape=[840, 64, 512],
                update_shape=[1, 19, 4096],
                batch_num=1,
                input_range=1.0,
                is_random_indice=1,
                new_mode=True,
            ),
            SetKvOpConfig(
                input_shape=[16384, 16, 512],
                update_shape=[1, 16 * 4096, 512],
                batch_num=16,
                input_range=1.0,
                is_random_indice=1,
            ),
        ]
        return test_cases
