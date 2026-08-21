import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Tuple, Callable
import numpy as np


@dataclass
class LinearW8A16OpConfig(BaseOpConfig):
    lshape: List[int]
    rshape: List[int]
    oshape: List[int] = field(default_factory=list)
    max_lshape: List[int] = field(default_factory=list)
    max_rshape: List[int] = field(default_factory=list)
    dtype: str = "bf16"
    has_bias: bool = False
    seed: int = 0
    input_range: float = 1.0

    def __post_init__(self):
        if not self.oshape:
            self.oshape = self.lshape[:-1] + [self.rshape[-1]]
        if not self.max_lshape:
            self.max_lshape = self.lshape.copy()
        if not self.max_rshape:
            self.max_rshape = self.rshape.copy()

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestLinearW8A16(BaseTestOp):
    CONFIG_CLS = LinearW8A16OpConfig

    def _init_params(self):
        pass

    def _create_weights(self):
        cfg = self.config
        float_linear = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
        self._rtn_quant(float_linear.weight)

    def _compress_weight(self, weight):
        # Unpack 4-bit values and interpret them as signed integers
        bits = 8
        compress_ratio = int(32 / bits)
        weight = weight.to(torch.int32)
        if weight.shape[1] % compress_ratio != 0:
            logger.error(
                f"weight shape[1]={weight.shape[1]} must be multiple of compress_ratio={compress_ratio}"
            )
            sys.exit(-1)
        qweight = torch.zeros(
            (weight.shape[0], weight.shape[1] // compress_ratio), dtype=torch.int32
        )
        idx_list = list(range(qweight.shape[1]))

        for j in range(0, compress_ratio):
            idx = (np.array(idx_list) * compress_ratio + j).tolist()
            shift_amount = j
            # 动态生成mask，兼容4-bit和8-bit
            mask_val = (2**bits - 1) << (shift_amount * bits)
            mask = torch.tensor(mask_val).to(torch.int32)
            # 应用左移操作
            qweight[:, idx_list] |= (weight[:, idx] << (shift_amount * bits)) & mask

        return qweight

    def _rtn_quant(
        self, ori_weight, group_size=128, bits=8, sym=True, reserve_float_weight=False
    ):
        weight = ori_weight.detach().clone()
        original_shape = weight.shape
        n, c = None, None
        if weight.dim() == 4:
            n, c, cin, cout = weight.shape  # [n, c, cin, cout/cr]
            weight = weight.reshape(-1, cout).T  # [cin, cout] -> [cout, cin]
        cout, cin = weight.shape
        q_max = 2 ** (bits - 1) - 1
        q_min = -q_max
        compress_ratio = 32 // bits
        assert cin % group_size == 0
        weight = weight.reshape((cout, int(cin / group_size), group_size))
        weight_max = weight.max(2)[0][:, :]
        weight_min = weight.min(2)[0][:, :]
        tmp = (weight_min == 0) & (weight_max == 0)
        weight_min[tmp] = -1
        weight_max[tmp] = +1

        if sym:
            weight_max = weight.abs().max(2)[0][:, :]
            scales = weight_max.to(torch.float32) / q_max
            qzeros = torch.zeros_like(scales)
        else:
            scales = (weight_max - weight_min).to(torch.float32) / (q_max - q_min)
            qzeros = torch.round(-weight_min / scales) + q_min

        scales = scales.unsqueeze(-1)
        qzeros = qzeros.unsqueeze(-1).to(torch.int32)
        scale_zeros = qzeros * scales
        idx = list(range(int(cin / group_size)))
        intweight = torch.round(
            ((weight[:, idx] + scale_zeros[:, idx]) / scales[:, idx]).float()
        ).to(torch.int)
        intweight = intweight.reshape([cout, cin])
        scales = scales.squeeze(-1).t()
        intweight = intweight.t()
        qzeros = qzeros.squeeze(-1).t()
        pack_qweight = self._compress_weight(intweight)
        pack_qzeros = self._compress_weight(qzeros)

        self.qweight = torch.nn.Parameter(
            pack_qweight.to(torch.int32).contiguous(), requires_grad=False
        )
        self.qzeros = torch.nn.Parameter(
            pack_qzeros.to(torch.int32).contiguous(), requires_grad=False
        )
        self.scales = torch.nn.Parameter(
            scales.to(torch.bfloat16).contiguous(), requires_grad=False
        )

        if len(original_shape) == 4:
            # [n * c * cin, cout/cr] -> [n, c, cin, cout/cr]
            self.qweight.data = self.qweight.data.reshape(
                n, c, -1, self.qweight.shape[-1]
            )
            self.qzeros.data = self.qzeros.data.reshape(n, c, -1, self.qzeros.shape[-1])
            self.scales.data = self.scales.data.reshape(n, c, -1, self.scales.shape[-1])

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.ops.rpu.linear_w8a16(
            input_tensor, self.qweight, self.qzeros, self.scales
        )

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=torch.bfloat16)
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[LinearW8A16OpConfig]:
        test_cases = [
            LinearW8A16OpConfig(
                lshape=[1, 4, 128],
                rshape=[128, 128],
                oshape=[1, 4, 128],
                has_bias=False,
                input_range=2.0,
            ),
        ]

        return test_cases
