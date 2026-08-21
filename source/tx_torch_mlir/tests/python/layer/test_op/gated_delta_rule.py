import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Tuple


@dataclass
class GatedDeltaRuleConfig(BaseOpConfig):
    query_shape: List[int]
    key_shape: List[int]
    value_shape: List[int]
    g_shape: List[int]
    beta_shape: List[int]
    recurrent_states_shape: List[
        int
    ]  # [page_num, head_num, block_size, head_dim]; per-page numel must be >= value_heads*head_k_dim*head_v_dim

    q_lens_value: List[int]
    pre_state_indices_value: List[int]
    cur_state_indices_value: List[int]

    chunk_size: int = 512

    # data type
    dtype: str = "bf16"
    seed: int = 0


class TestGatedDeltaRule(BaseTestOp):
    CONFIG_CLS = GatedDeltaRuleConfig

    def forward(self, *inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        query = inputs[0]
        key = inputs[1]
        value = inputs[2]
        g = inputs[3]
        beta = inputs[4]
        recurrent_states = inputs[5]

        q_lens = inputs[6]
        pre_state_indices = inputs[7]
        cur_state_indices = inputs[8]
        mask_g = inputs[9]
        mask_chunk = inputs[10]
        eye = inputs[11]

        scale = 1 / (key.shape[-1] ** 0.5)

        result = torch.ops.rpu.gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            recurrent_states=recurrent_states,
            scale=scale,
            q_lens=q_lens,
            pre_state_indices=pre_state_indices,
            cur_state_indices=cur_state_indices,
            mask_g=mask_g,
            mask_chunk=mask_chunk,
            eye=eye,
        )

        return result

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        q_lens_value = config.q_lens_value
        pre_state_indices_value = config.pre_state_indices_value
        cur_state_indices_value = config.cur_state_indices_value

        query = torch.randn(config.query_shape, dtype=self.get_input_dtypes()[0])
        key = torch.randn(config.key_shape, dtype=self.get_input_dtypes()[0])
        value = torch.randn(config.value_shape, dtype=self.get_input_dtypes()[0])
        g = torch.randn(config.g_shape, dtype=self.get_input_dtypes()[0])
        beta = torch.randn(config.beta_shape, dtype=self.get_input_dtypes()[0])
        recurrent_states = torch.randn(
            config.recurrent_states_shape, dtype=self.get_input_dtypes()[0]
        )

        mask_g = torch.ones(
            config.chunk_size, config.chunk_size, dtype=self.get_input_dtypes()[0]
        ).tril()
        mask_chunk = torch.ones(
            config.chunk_size, config.chunk_size, dtype=self.get_input_dtypes()[0]
        ).tril(diagonal=-1)
        eye = torch.eye(config.chunk_size, dtype=self.get_input_dtypes()[0])

        q_lens = torch.tensor(q_lens_value, dtype=torch.int64).unsqueeze(-1)
        pre_state_indices = torch.tensor(
            pre_state_indices_value, dtype=torch.int32
        ).unsqueeze(-1)
        cur_state_indices = torch.tensor(
            cur_state_indices_value, dtype=torch.int32
        ).unsqueeze(-1)
        return [
            query,
            key,
            value,
            g,
            beta,
            recurrent_states,
            q_lens,
            pre_state_indices,
            cur_state_indices,
            mask_g,
            mask_chunk,
            eye,
        ]

    @classmethod
    def create_test_cases(cls) -> List[GatedDeltaRuleConfig]:
        test_cases = [
            # 5 batches, decode (q_len=1): no prior state (pre=-1 => zeros), write to distinct slots
            GatedDeltaRuleConfig(
                query_shape=[1, 5, 2, 128],
                key_shape=[1, 5, 2, 128],
                value_shape=[1, 5, 4, 128],
                g_shape=[1, 5, 4],
                beta_shape=[1, 5, 4],
                recurrent_states_shape=[16, 4, 128, 128],
                q_lens_value=[1, 1, 1, 1, 1],
                pre_state_indices_value=[-1, -1, -1, -1, -1],
                cur_state_indices_value=[0, 1, 2, 3, 4],
                chunk_size=64,
            ),
            # 1 batch, decode: read & write the same slot (in-place continuation)
            GatedDeltaRuleConfig(
                query_shape=[1, 1, 2, 128],
                key_shape=[1, 1, 2, 128],
                value_shape=[1, 1, 4, 128],
                g_shape=[1, 1, 4],
                beta_shape=[1, 1, 4],
                recurrent_states_shape=[16, 4, 128, 128],
                q_lens_value=[1],
                pre_state_indices_value=[0],
                cur_state_indices_value=[0],
                chunk_size=64,
            ),
            # 1 batch, decode: KV-cache style, read slot 2 then write to a different slot 7
            GatedDeltaRuleConfig(
                query_shape=[1, 1, 2, 128],
                key_shape=[1, 1, 2, 128],
                value_shape=[1, 1, 4, 128],
                g_shape=[1, 1, 4],
                beta_shape=[1, 1, 4],
                recurrent_states_shape=[16, 8, 128, 128],
                q_lens_value=[1],
                pre_state_indices_value=[2],
                cur_state_indices_value=[7],
                chunk_size=64,
            ),
            # prefill: single batch with q_len>1 (chunk path), fresh start (pre=-1), write slot 0
            #     query_shape = [1, 64, 2, 128],
            #     key_shape = [1, 64, 2, 128],
            #     value_shape = [1, 64, 4, 128],
            #     g_shape = [1, 64, 4],
            #     beta_shape = [1, 64, 4],
            #     recurrent_states_shape = [16, 4, 128, 128],
            #     q_lens_value = [64],
            #     pre_state_indices_value = [-1],
            #     cur_state_indices_value = [0],
            #     chunk_size = 64
            # ),
            # prefill: single batch with q_len>1 (chunk path), fresh start (pre=-1), write slot 0
            #     query_shape = [1, 65, 2, 128],
            #     key_shape = [1, 65, 2, 128],
            #     value_shape = [1, 65, 4, 128],
            #     g_shape = [1, 65, 4],
            #     beta_shape = [1, 65, 4],
            #     recurrent_states_shape = [16, 4, 128, 128],
            #     q_lens_value = [65],
            #     pre_state_indices_value = [-1],
            #     cur_state_indices_value = [0],
            #     chunk_size = 64
            # ),
            # prefill: single batch q_len>1, continue from an existing state (read & write slot 2)
            #     query_shape = [1, 64, 2, 128],
            #     key_shape = [1, 64, 2, 128],
            #     value_shape = [1, 64, 4, 128],
            #     g_shape = [1, 64, 4],
            #     beta_shape = [1, 64, 4],
            #     recurrent_states_shape = [16, 64, 128, 128],
            #     q_lens_value = [64],
            #     pre_state_indices_value = [2],
            #     cur_state_indices_value = [2],
            #     chunk_size = 64
            # ),
            # mixed: 3 batches [decode, prefill, decode], seq = 1+8+1 = 10
            #   b0 decode read/write slot 0; b1 prefill fresh(-1)->slot 5; b2 decode read/write slot 3
            GatedDeltaRuleConfig(
                query_shape=[1, 10, 2, 128],
                key_shape=[1, 10, 2, 128],
                value_shape=[1, 10, 4, 128],
                g_shape=[1, 10, 4],
                beta_shape=[1, 10, 4],
                recurrent_states_shape=[16, 8, 128, 128],
                q_lens_value=[1, 8, 1],
                pre_state_indices_value=[0, -1, 3],
                cur_state_indices_value=[0, 5, 3],
                chunk_size=64,
            ),
        ]

        return test_cases
