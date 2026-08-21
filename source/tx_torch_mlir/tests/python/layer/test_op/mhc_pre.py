import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn.functional as F
from typing import List, Tuple
from dataclasses import dataclass
from utils import BaseTestOp, BaseOpConfig, _resolve_dtype


@dataclass
class HcPreConfig(BaseOpConfig):
    x_shape: List[int]
    hc_fn_shape: List[int]
    hc_scale_shape: List[int]
    hc_base_shape: List[int]

    hc_mult: int = 4
    sinkhorn_iters: int = 20
    norm_eps: float = 1e-6
    epsilon: float = 1e-6

    # data type（用于 hc_fn 权重矩阵）
    dtype: str = "float16"
    seed: int = 0

    @property
    def hc_dim(self) -> int:
        return self.hc_mult * self.x_shape[-1]

    @property
    def num_inputs(self) -> int:
        return 5

    def get_input_shapes(self) -> List[List[int]]:
        return [
            self.x_shape,
            self.hc_fn_shape,
            self.hc_scale_shape,
            self.hc_base_shape,
            [self.hc_dim],  # hc_ones_weight
        ]


class TestMhcPre(BaseTestOp):
    """
    使用散算子（rms_norm_op + linear + hc_split_sinkhorn + matmul）
    复现 Block.hc_pre 的计算流程，与 deepseek_v4_model.py 保持一致。

    所有权重作为 forward 的直接输入传入（而非 register_buffer），
    确保 gen_input_data 返回的 tensor 数量与 MLIR 函数参数数一致。
    """

    CONFIG_CLS = HcPreConfig

    def get_input_dtypes(self) -> List[torch.dtype]:
        config = self.config
        w_dtype = _resolve_dtype(config.dtype)
        if w_dtype is None:
            w_dtype = torch.float16
        return [
            torch.float32,  # x
            w_dtype,  # hc_fn
            torch.float32,  # hc_scale
            torch.float32,  # hc_base
            torch.float32,  # hc_ones_weight
        ]

    def forward(
        self, *inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = inputs[0]
        hc_fn = inputs[1]
        hc_scale = inputs[2]
        hc_base = inputs[3]
        hc_ones_weight = inputs[4]

        shape, dtype = x.size(), x.dtype

        x_flat = x.flatten(2)
        x_bf16 = x_flat if x_flat.dtype == torch.bfloat16 else x_flat.to(torch.bfloat16)
        x_norm = torch.ops.rpu.rms_norm_op(x_bf16, hc_ones_weight, self.config.norm_eps)
        mixes = F.linear(x_norm.float(), hc_fn.float())
        pre, post, comb = torch.ops.rpu.hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            self.config.hc_mult,
            self.config.sinkhorn_iters,
            self.config.epsilon,
        )
        y = torch.matmul(
            pre.unsqueeze(2).to(torch.bfloat16), x_bf16.view(shape)
        ).squeeze(2)
        return y, post, comb

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        dtypes = self.get_input_dtypes()

        x = torch.randn(config.x_shape, dtype=torch.float32)
        hc_fn = torch.randn(config.hc_fn_shape, dtype=dtypes[1])
        hc_scale = torch.randn(config.hc_scale_shape, dtype=torch.float32)
        hc_base = torch.randn(config.hc_base_shape, dtype=torch.float32)
        # hc_ones_weight: 全一张量，用于 rms_norm_op 跳过权重乘法（纯归一化）
        hc_ones_weight = torch.ones(config.hc_dim, dtype=torch.float32)

        return [x, hc_fn, hc_scale, hc_base, hc_ones_weight]

    @classmethod
    def create_test_cases(cls) -> List[HcPreConfig]:
        return [
            HcPreConfig(
                x_shape=[1, 1, 4, 4096],
                hc_fn_shape=[24, 16384],
                hc_scale_shape=[3],
                hc_base_shape=[24],
                hc_mult=4,
                sinkhorn_iters=20,
                epsilon=1e-6,
                dtype="bf16",
            ),
        ]
