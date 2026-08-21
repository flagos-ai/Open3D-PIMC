import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Tuple


@dataclass
class HcSplitSinkHornConfig(BaseOpConfig):
    mixes_shape: List[int]
    hc_scale_shape: List[int]
    hc_base_shape: List[int]

    hc_mult: int = 4
    sinkhorn_iters: int = 20
    eps: float = 1e-6

    # data type
    dtype: str = "float32"
    seed: int = 0


class TestHcSplitSinkHorn(BaseTestOp):
    CONFIG_CLS = HcSplitSinkHornConfig

    def forward(
        self, *inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mixes = inputs[0]
        hc_scale = inputs[1]
        hc_base = inputs[2]

        hc_mult = self.config.hc_mult
        sinkhorn_iters = self.config.sinkhorn_iters
        eps = self.config.eps

        pre, post, comb = torch.ops.rpu.hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            hc_mult=hc_mult,
            sinkhorn_iters=sinkhorn_iters,
            eps=eps,
        )

        return pre, post, comb

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config

        mixes = torch.randn(config.mixes_shape, dtype=self.get_input_dtypes()[0])
        hc_scale = torch.randn(config.hc_scale_shape, dtype=self.get_input_dtypes()[0])
        hc_base = torch.randn(config.hc_base_shape, dtype=self.get_input_dtypes()[0])

        return [mixes, hc_scale, hc_base]

    @classmethod
    def create_test_cases(cls) -> List[HcSplitSinkHornConfig]:
        test_cases = [
            HcSplitSinkHornConfig(
                mixes_shape=[1, 32, 24],
                hc_scale_shape=[3],
                hc_base_shape=[24],
                hc_mult=4,
                sinkhorn_iters=20,
                eps=1e-6,
                dtype="float32",
            ),
            HcSplitSinkHornConfig(
                mixes_shape=[1, 6, 24],
                hc_scale_shape=[3],
                hc_base_shape=[24],
                hc_mult=4,
                sinkhorn_iters=20,
                eps=1e-6,
                dtype="bf16",
            ),
        ]

        return test_cases
