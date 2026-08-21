import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Tuple, Callable


@dataclass
class LinearW8A8OpConfig(BaseOpConfig):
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
            self.oshape = self.lshape[:-1] + [self.rshape[0]]
        if not self.max_lshape:
            self.max_lshape = self.lshape.copy()
        if not self.max_rshape:
            self.max_rshape = self.rshape.copy()

    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestLinearW8A8(BaseTestOp):
    CONFIG_CLS = LinearW8A8OpConfig

    def _init_params(self):
        pass

    def _create_weights(self):
        float_linear = nn.Linear(
            128, 32, bias=False, dtype=torch.bfloat16
        )  # 需要带bias的话就去掉 bias=False
        input_scale = torch.tensor([0.8])
        self.tp = input_scale.numel()
        self.tg = None
        dtype = float_linear.weight.dtype
        self.psum_dtype = torch.bfloat16
        self.weight_bit = 8
        self.input_bit = 8
        # 不管input_scale是0-dim还是1-dim，统一转换成1-dim
        input_scale = torch.tensor(input_scale).view(-1)
        self.name = (
            float_linear.name
            if hasattr(float_linear, "name")
            else float_linear.__class__.__name__
        )
        self.all_reduce = False
        weight_scale = getattr(float_linear, "weight_scale", None)
        self.weight, self.weight_scale = self._quantize_weight_by_channel(
            float_linear.weight.detach(),
            tp=self.tp,
            scale=weight_scale,
            bit=self.weight_bit,
        )
        if self.weight_scale.dim() > 1:
            output_scale = self.weight_scale.to(torch.float32) * input_scale.unsqueeze(
                1
            ).to(torch.float32)
        else:
            output_scale = self.weight_scale.to(torch.float32) * input_scale.to(
                torch.float32
            )

        self.input_scale = torch.nn.Parameter(
            (1.0 / input_scale).to(dtype), requires_grad=False
        )
        self.weight = torch.nn.Parameter(self.weight.contiguous(), requires_grad=False)
        self.output_scale = torch.nn.Parameter(
            output_scale.to(self.psum_dtype), requires_grad=False
        )
        self.weight_scale = torch.nn.Parameter(
            self.weight_scale.to(dtype), requires_grad=False
        )
        self.output_zp = 0
        self.bias = float_linear.bias
        if self.bias is not None:
            self.bias = torch.nn.Parameter(self.bias, requires_grad=False)
        self.float_weight = float_linear.weight

    def _quantize_weight_by_channel(
        self, weight_ori, trans=True, tp=1, scale=None, bit=8
    ):
        """
        matmul:[b, m, k] * [b, k, n] -> [b, m, n]
        linear(need trans=True):
            input:[*, k]
            weight:[n, k]
            output:[*, n]
        conv1d:
            weight:[out_channel, in_channel, kernel_size]
        conv2d:
            weight:[out_channel, in_channel, kernel_size, kernel_size]
        """
        assert bit in [4, 8], "weight width only support [4,8]"
        weight = weight_ori.to(torch.float32)
        w_dim = weight_ori.dim()
        weight_org_shape = weight_ori.shape
        out_feature = weight_org_shape[0]
        max_pos = 127
        max_neg = -128
        if bit == 4:
            max_pos = 7
            max_neg = -8
        if trans:
            if w_dim in [3, 4]:
                weight = weight.view(out_feature, -1)
            weight = torch.transpose(weight, 0, 1)
        if scale is not None:
            w_scale = torch.tensor(scale).reshape(-1, out_feature)
        else:
            max_c = weight.flatten(0, -2).abs().reshape(tp, -1, out_feature).amax(dim=1)
            w_scale = max_c / max_pos
        max_scale = torch.max(w_scale)
        # 计算各channel scale与最大scale的比例，为避免q值异常极小的scale替换为最大scale
        scale_ratio_per_channel = w_scale / max_scale
        w_scale = torch.where(scale_ratio_per_channel < 1e-4, max_scale, w_scale)
        qweight = (
            torch.clamp(
                torch.div(
                    weight.reshape(tp, -1, out_feature), w_scale.unsqueeze(1)
                ).round(),
                max_neg,
                max_pos,
            )
            .flatten(0, 1)
            .to(torch.int8)
        )
        if trans:
            qweight = torch.transpose(qweight, 0, 1)
        qweight = qweight.view(weight_org_shape)
        return qweight, w_scale.squeeze(0)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return torch.ops.rpu.linear_w8a8(
            input_tensor, self.weight, self.input_scale, self.output_scale
        )  # option : zero_point / zp_sum / bias

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=torch.bfloat16)
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[LinearW8A8OpConfig]:
        test_cases = [
            LinearW8A8OpConfig(
                lshape=[1, 4, 128],
                rshape=[32, 128],
                oshape=[1, 4, 32],
                has_bias=False,
                input_range=2.0,
            ),
        ]

        return test_cases
