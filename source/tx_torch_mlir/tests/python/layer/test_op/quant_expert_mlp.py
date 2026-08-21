import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List, Tuple
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig


@dataclass
class QuantExpertMLPOpConfig(BaseOpConfig):
    lshape: List[int]
    expert_id_shape: List[int]
    oshape: List[int] = field(default_factory=list)

    dtype: str = "bfloat16"
    seed: int = 0
    input_range: float = 1.0

    hidden_size: int = 7168
    intermediate_size: int = 64
    expert_total_num: int = 256
    expert_select_num: int = 8
    group_size: int = 64
    weight_width: int = 4  # 4个int8 pack成1个int32

    def __post_init__(self):
        B, S, H = self.lshape

        assert (
            H == self.hidden_size
        ), f"lshape hidden_size ({H}) must equal config.hidden_size ({self.hidden_size})"

        if not self.expert_id_shape:
            self.expert_id_shape = [B, S, self.expert_select_num]

        assert len(self.expert_id_shape) == 3, "expert_id_shape must be [B, S, K]"
        assert self.expert_id_shape[0] == B
        assert self.expert_id_shape[1] == S
        assert self.expert_id_shape[2] == self.expert_select_num

        if not self.oshape:
            self.oshape = [B, S * self.expert_select_num, H]

    @property
    def num_inputs(self) -> int:
        return 2

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape, self.expert_id_shape]


class TestQuantExpertMLP(BaseTestOp):
    CONFIG_CLS = QuantExpertMLPOpConfig

    def _init_params(self):
        if not isinstance(self.config, QuantExpertMLPOpConfig):
            cfg = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = QuantExpertMLPOpConfig.from_dict(cfg)

        torch.manual_seed(self.config.seed)

    # =========================
    # helper: pack 4 x int8 -> int32
    # =========================
    def _compress_weight(self, x: torch.Tensor) -> torch.Tensor:
        """
        pack last dim: [..., K] int tensor -> [..., K/4] int32
        每4个int8打成1个int32，和当前测试里 down_qweight 的布局一致
        """
        assert x.dtype in (torch.int32, torch.int, torch.int64, torch.int16, torch.int8)
        assert x.shape[-1] % 4 == 0, f"last dim {x.shape[-1]} must be divisible by 4"

        x = x.to(torch.int32)
        x0 = x[..., 0::4] & 0xFF
        x1 = x[..., 1::4] & 0xFF
        x2 = x[..., 2::4] & 0xFF
        x3 = x[..., 3::4] & 0xFF

        packed = x0 | (x1 << 8) | (x2 << 16) | (x3 << 24)
        return packed.contiguous()

    # =========================
    # helper: symmetric int8 quant for up/gate
    # 原始weight shape: [E, I, H]  (cout, cin)
    # 输出:
    #   qweight: [E, I, H] int8
    #   scales : [E, I] bf16
    # =========================
    def _quantize_w8_per_output_channel(
        self, weight: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对每个expert的每个输出通道做对称int8量化
        weight: [E, I, H]
        """
        qmax = 127.0
        # 沿输入维 H 求每个输出通道的最大绝对值
        max_abs = weight.abs().amax(dim=2)  # [E, I]
        max_abs = torch.where(max_abs == 0, torch.ones_like(max_abs), max_abs)

        scales = (max_abs / qmax).to(torch.float32)  # [E, I]
        qweight = (
            torch.round(weight / scales.unsqueeze(2)).clamp(-127, 127).to(torch.int8)
        )

        return qweight.contiguous(), scales.to(torch.bfloat16).contiguous()

    # =========================
    # helper: 参考你给的 _rtn_quant()
    # 用于 down_proj 这种 group-wise w8a16
    #
    # 输入 weight_2d: [cout, cin]
    # 输出:
    #   pack_qweight: [cin, cout/4] int32
    #   pack_qzeros : [cin/group_size, cout/4] int32
    #   scales      : [cin/group_size, cout] bf16
    # =========================
    def _rtn_quant_2d(
        self,
        ori_weight: torch.Tensor,
        group_size: int = 128,
        bits: int = 8,
        sym: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weight = ori_weight.detach().clone().to(torch.float32)
        assert weight.dim() == 2

        cout, cin = weight.shape
        assert cin % group_size == 0

        q_max = 2 ** (bits - 1) - 1
        q_min = -q_max

        weight = weight.reshape(cout, cin // group_size, group_size)
        weight_max = weight.max(dim=2)[0]
        weight_min = weight.min(dim=2)[0]

        tmp = (weight_min == 0) & (weight_max == 0)
        weight_min[tmp] = -1
        weight_max[tmp] = 1

        if sym:
            weight_max = weight.abs().max(dim=2)[0]
            scales = weight_max / q_max
            scales = torch.where(scales == 0, torch.ones_like(scales), scales)
            qzeros = torch.zeros_like(scales)
        else:
            scales = (weight_max - weight_min) / (q_max - q_min)
            scales = torch.where(scales == 0, torch.ones_like(scales), scales)
            qzeros = torch.round(-weight_min / scales) + q_min

        scales = scales.unsqueeze(-1)  # [cout, cin/group, 1]
        qzeros = qzeros.unsqueeze(-1).to(torch.int32)  # [cout, cin/group, 1]
        scale_zeros = qzeros * scales

        intweight = (
            torch.round(((weight + scale_zeros) / scales))
            .clamp(q_min, q_max)
            .to(torch.int32)
        )
        intweight = intweight.reshape(cout, cin)  # [cout, cin]

        # 按你给的实现转置
        scales = scales.squeeze(-1).t().contiguous()  # [cin/group, cout]
        qzeros = qzeros.squeeze(-1).t().contiguous()  # [cin/group, cout]
        intweight = intweight.t().contiguous()  # [cin, cout]

        pack_qweight = self._compress_weight(intweight)  # [cin, cout/4]
        pack_qzeros = self._compress_weight(qzeros)  # [cin/group, cout/4]

        return (
            pack_qweight.to(torch.int32).contiguous(),
            pack_qzeros.to(torch.int32).contiguous(),
            scales.to(torch.bfloat16).contiguous(),
        )

    # =========================
    # helper: 输入激活 scale
    # packed_in_scales shape 需要是 [hidden_size]
    # 所以这里按 hidden dim 做 per-channel scale
    # =========================
    def _calc_input_scales(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, S, H] bf16/fp32
        return: [H] bf16
        """
        x_fp32 = x.to(torch.float32)
        max_abs = x_fp32.abs().amax(dim=(0, 1, 2))  # [H]
        max_abs = torch.where(max_abs == 0, torch.ones_like(max_abs), max_abs)
        scales = (max_abs / 127.0).to(torch.bfloat16)
        return 1 / scales

    def _create_weights(self):
        cfg = self.config
        E = cfg.expert_total_num
        H = cfg.hidden_size
        I = cfg.intermediate_size
        G = cfg.group_size

        # -------------------------------------------------
        # 1) 先生成”原始浮点权重”
        #    up/gate: [E, I, H]  (cout, cin)
        #    down  : 原始矩阵按 [H, I] 做量化
        # -------------------------------------------------
        up_weight_fp = torch.randn(E, I, H, dtype=torch.float32)
        gate_weight_fp = torch.randn(E, I, H, dtype=torch.float32)

        # down 原始权重按 linear(out=H, in=I) 语义，即 [H, I]
        down_weight_fp = torch.randn(E, H, I, dtype=torch.float32)

        # -------------------------------------------------
        # 2) up/gate 做正规的 w8 量化
        #    qweight: [E, I, H] int8
        #    scales : [E, I] bf16
        # -------------------------------------------------
        up_qweight, up_scales = self._quantize_w8_per_output_channel(up_weight_fp)
        gate_qweight, gate_scales = self._quantize_w8_per_output_channel(gate_weight_fp)
        up_qweight = torch.clamp(up_qweight, -50, 50)
        gate_qweight = torch.clamp(gate_qweight, -50, 50)

        # -------------------------------------------------
        # 3) down 做 group-wise RTN 量化（参考你给的 _rtn_quant）
        #    对每个 expert 单独量化
        #    原始输入要求是 [cout, cin] = [H, I]
        #    输出:
        #      qweight: [I, H/4]
        #      qzeros : [I/G, H/4]
        #      scales : [I/G, H]
        # -------------------------------------------------
        down_qweight_list = []
        down_qzeros_list = []
        down_scales_list = []

        for e in range(E):
            qweight_e, qzeros_e, scales_e = self._rtn_quant_2d(
                down_weight_fp[e],
                group_size=G,
                bits=8,
                sym=False,
            )
            down_qweight_list.append(qweight_e)
            down_qzeros_list.append(qzeros_e)
            down_scales_list.append(scales_e)

        down_qweight = torch.stack(down_qweight_list, dim=0)  # [E, I, H/4]
        down_qzeros = torch.stack(down_qzeros_list, dim=0)  # [E, I/G, H/4]
        down_scales = torch.stack(down_scales_list, dim=0)  # [E, I/G, H]

        # -------------------------------------------------
        # 4) 保存成 Parameter
        # -------------------------------------------------
        self.packed_up_qweight = nn.Parameter(up_qweight, requires_grad=False)
        self.packed_up_scales = nn.Parameter(up_scales, requires_grad=False)

        self.packed_gate_qweight = nn.Parameter(gate_qweight, requires_grad=False)
        self.packed_gate_scales = nn.Parameter(gate_scales, requires_grad=False)

        self.packed_down_qweight = nn.Parameter(
            down_qweight.to(torch.int32).contiguous(), requires_grad=False
        )
        self.packed_down_zeros = nn.Parameter(
            down_qzeros.to(torch.int32).contiguous(), requires_grad=False
        )
        self.packed_down_scales = nn.Parameter(
            down_scales.to(torch.bfloat16).contiguous(), requires_grad=False
        )

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        expert_id = inputs[1]

        return torch.ops.rpu.expert_mlp_quant_op(
            input_tensor,
            expert_id,
            None,
            self.packed_in_scales,
            self.packed_up_qweight,
            self.packed_up_scales,
            self.packed_gate_qweight,
            self.packed_gate_scales,
            self.packed_down_qweight,
            self.packed_down_zeros,
            self.packed_down_scales,
            self.config.expert_total_num,
            self.config.expert_select_num,
            None,
            None,
        )

    def gen_input_data(self) -> List[torch.Tensor]:
        cfg = self.config

        # -----------------------------------------
        # 先生成“原始 bf16 激活”
        # 再从原始激活统计 packed_in_scales
        # -----------------------------------------
        input_data = ((torch.rand(cfg.lshape, dtype=torch.float32) * 2 - 1)).to(
            torch.bfloat16
        )

        self.packed_in_scales = nn.Parameter(
            self._calc_input_scales(input_data),
            requires_grad=False,
        )

        expert_id = torch.randint(
            low=0,
            high=cfg.expert_total_num,
            size=cfg.expert_id_shape,
            dtype=torch.int32,
        )

        return [input_data.contiguous(), expert_id.contiguous()]

    @classmethod
    def create_test_cases(cls) -> List[QuantExpertMLPOpConfig]:
        return [
            QuantExpertMLPOpConfig(
                lshape=[1, 1, 7168],
                expert_id_shape=[1, 1, 1],
                oshape=[1, 1, 7168],
                dtype="bfloat16",
                input_range=1.0,
                hidden_size=7168,
                intermediate_size=64,
                expert_total_num=4,
                expert_select_num=1,
                group_size=64,
            ),
        ]
        return test_cases
