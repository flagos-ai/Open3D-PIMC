import torch
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops


@dataclass
class FusedTopKOpConfig(BaseOpConfig):
    # input shape: [head_num, seq_len, head_dim]
    ishape: List[int]
    wshape: List[int]
    # data type
    dtype: str = "bf16"
    seed: int = 0
    topk: int = 8
    has_bias: bool = (False,)
    tid2eid_shape: List[int] = None
    inputids_shape: List[int] = None
    mul_weights: float = 1.0


class TestFusedTopK(BaseTestOp):
    CONFIG_CLS = FusedTopKOpConfig

    def _create_weights(self):
        self.topk = self.config.topk
        config = self.config
        if config.has_bias:
            self.bias = nn.Parameter(
                torch.randn(config.ishape[-1], dtype=self.get_input_dtypes()[0]),
                requires_grad=False,
            )
            self.register_parameter("bias", self.bias)
        else:
            self.bias = None

        if config.tid2eid_shape is not None:
            num_expert = config.ishape[-1]
            num_rows, k = config.tid2eid_shape  # [129280, 8]

            self.tid2eid = nn.Parameter(
                torch.stack(
                    [
                        torch.randperm(num_expert, dtype=torch.int32)[:k]
                        for _ in range(num_rows)
                    ],
                    dim=0,
                ),
                requires_grad=False,
            )

            #     requires_grad=False
            # )
            self.register_parameter("tid2eid", self.tid2eid)

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
        input_data_list = []
        scores = torch.rand(shape, dtype=self.get_input_dtypes()[0])
        input_data_list.append(scores)
        if config.inputids_shape is not None:
            input_ids = torch.randint(
                0, config.tid2eid_shape[0], config.inputids_shape, dtype=torch.int64
            )
            input_data_list.append(input_ids)
        return input_data_list

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        scores = inputs[0]
        tid2eid = None
        if len(inputs) > 1:
            input_ids = inputs[1]
            tid2eid = self.tid2eid
        else:
            input_ids = None
        return torch.ops.rpu.fused_topk_op(
            scores, self.topk, self.bias, tid2eid, input_ids, self.config.mul_weights
        )

    def get_weight_dtype(self) -> torch.dtype:
        return torch.float32

    @classmethod
    def create_test_cases(cls) -> List[FusedTopKOpConfig]:
        num_expert = 256
        topk = 8
        vocab_size = 129280
        n_activated_experts = 8
        test_cases = [
            FusedTopKOpConfig(
                ishape=[1, 512, num_expert],
                wshape=[num_expert],
                dtype="bf16",
                has_bias=False,
                tid2eid_shape=[vocab_size, n_activated_experts],
                inputids_shape=[1, 512],
            ),
            FusedTopKOpConfig(
                ishape=[1, 1, num_expert],
                wshape=[num_expert],
                dtype="bf16",
                topk=topk,
                has_bias=False,
            ),
            FusedTopKOpConfig(
                ishape=[1, 128, num_expert],
                wshape=[num_expert],
                dtype="bf16",
                topk=topk,
                has_bias=True,
            ),
            FusedTopKOpConfig(
                ishape=[1, 64, num_expert],
                wshape=[num_expert],
                dtype="bf16",
                topk=topk,
                has_bias=False,
                mul_weights=0.5,
            ),
        ]

        return test_cases
