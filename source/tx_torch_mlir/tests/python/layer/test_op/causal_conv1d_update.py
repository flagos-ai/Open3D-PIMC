import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class CausalConv1dUpdateOpConfig(BaseOpConfig):
    hidden_states_shape: List[int]  # [1, q_len, conv_dim]
    conv_states_shape: List[int]  # [page_num, head_num, block_size, head_dim]
    weight_shape: List[int]  # [conv_dim, 1, conv_kernel_size, 1]
    q_lens_value: List[int]  # [batch_num]
    current_indices_value: List[int]  # [batch_num]  write target
    pre_indices_value: List[int]  # [batch_num]  read source, -1 means skip
    # data type
    dtype: str = "bf16"
    seed: int = 0

    @property
    def num_inputs(self) -> int:
        return 6

    def get_input_shapes(self) -> List[List[int]]:
        return [
            self.hidden_states_shape,
            self.conv_states_shape,
            self.weight_shape,
            [len(self.q_lens_value), 1],
            [len(self.current_indices_value), 1],
            [len(self.pre_indices_value), 1],
        ]


class TestCausalConv1dUpdate(BaseTestOp):
    CONFIG_CLS = CausalConv1dUpdateOpConfig

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        hidden_states = inputs[0]
        conv_states = inputs[1]
        weight = inputs[2]
        q_lens = inputs[3]
        current_indices = inputs[4]
        pre_indices = inputs[5]

        result = torch.ops.rpu.causal_conv1d_update(
            hidden_states,
            conv_states,
            weight,
            q_lens,
            current_indices,
            pre_indices,
        )
        return result

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        hidden_states_shape = config.hidden_states_shape
        conv_states_shape = config.conv_states_shape
        weight_shape = config.weight_shape
        q_lens_value = config.q_lens_value
        current_indices_value = config.current_indices_value
        pre_indices_value = config.pre_indices_value

        hidden_states = torch.randn(
            hidden_states_shape, dtype=self.get_input_dtypes()[0]
        )
        conv_states = torch.randn(conv_states_shape, dtype=self.get_input_dtypes()[0])
        weight = torch.randn(weight_shape, dtype=self.get_input_dtypes()[0])
        q_lens = torch.tensor(q_lens_value, dtype=torch.int64).unsqueeze(-1)
        current_indices = torch.tensor(
            current_indices_value, dtype=torch.int64
        ).unsqueeze(-1)
        pre_indices = torch.tensor(pre_indices_value, dtype=torch.int64).unsqueeze(-1)
        return [
            hidden_states,
            conv_states,
            weight,
            q_lens,
            current_indices,
            pre_indices,
        ]

    @classmethod
    def create_test_cases(cls) -> List[CausalConv1dUpdateOpConfig]:
        test_cases = [
            # Case 1: single batch, single token, first step (pre=-1, zero conv state)
            CausalConv1dUpdateOpConfig(
                hidden_states_shape=[1, 1, 128],
                conv_states_shape=[8, 8, 64, 16],  # page=8, head=8, block=64, dim=16
                weight_shape=[128, 1, 4, 1],  # conv_dim=128, kernel=4
                q_lens_value=[1],
                current_indices_value=[0],
                pre_indices_value=[-1],  # no previous state
            ),
            # Case 2: single batch, single token, sequential step (pre=previous block)
            CausalConv1dUpdateOpConfig(
                hidden_states_shape=[1, 1, 128],
                conv_states_shape=[8, 8, 64, 16],
                weight_shape=[128, 1, 4, 1],
                q_lens_value=[1],
                current_indices_value=[1],
                pre_indices_value=[0],  # read from block 0
            ),
            # Case 3: two batches with different q_lens (prefill + decode mixed)
            CausalConv1dUpdateOpConfig(
                hidden_states_shape=[1, 3, 128],
                conv_states_shape=[8, 8, 64, 16],
                weight_shape=[128, 1, 4, 1],
                q_lens_value=[2, 1],
                current_indices_value=[0, 1],
                pre_indices_value=[
                    -1,
                    0,
                ],  # batch0: first step, batch1: read from block0
            ),
            # Case 4: single batch, multi-token prefill
            CausalConv1dUpdateOpConfig(
                hidden_states_shape=[1, 5, 256],
                conv_states_shape=[8, 16, 64, 16],  # page=8, head=16, block=64, dim=16
                weight_shape=[256, 1, 4, 1],  # conv_dim=256, kernel=4
                q_lens_value=[5],
                current_indices_value=[0],
                pre_indices_value=[-1],
            ),
            # Case 5: two batches, both prefill
            CausalConv1dUpdateOpConfig(
                hidden_states_shape=[1, 5, 256],
                conv_states_shape=[8, 16, 64, 16],
                weight_shape=[256, 1, 4, 1],
                q_lens_value=[2, 3],
                current_indices_value=[0, 1],
                pre_indices_value=[-1, -1],
            ),
            # Case 6: three batches, mixed prefill + decode + chain
            CausalConv1dUpdateOpConfig(
                hidden_states_shape=[1, 5, 256],
                conv_states_shape=[8, 16, 64, 16],
                weight_shape=[256, 1, 4, 1],
                q_lens_value=[3, 1, 1],
                current_indices_value=[0, 1, 2],
                pre_indices_value=[
                    -1,
                    0,
                    1,
                ],  # batch0: first, batch1: read from 0, batch2: read from 1
            ),
        ]
        return test_cases
