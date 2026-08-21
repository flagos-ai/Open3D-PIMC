import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from transformers.activations import ACT2FN


@dataclass
class MLPConfig(BaseOpConfig):
    lshape: List[int]
    # rshape: List[int]
    oshape: List[int] = field(default_factory=list)
    # max_lshape: List[int] = field(default_factory=list)
    # max_rshape: List[int] = field(default_factory=list)
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 1.0
    hidden_size: int = 512
    intermediate_size: int = 4096
    hidden_act: str = "silu"

    #         # 自动计算输出形状
    @property
    def num_inputs(self) -> int:
        return 1

    def get_input_shapes(self) -> List[List[int]]:
        return [self.lshape]


class TestMLP(BaseTestOp):
    CONFIG_CLS = MLPConfig

    def __init__(self, config, show=False):
        super().__init__(config, show)
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bf16": torch.bfloat16,
        }
        target_dtype = dtype_map.get(config.dtype, torch.float16)
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.hidden_act = config.hidden_act
        self.gate_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=False, dtype=target_dtype
        )
        self.up_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=False, dtype=target_dtype
        )
        self.down_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=False, dtype=target_dtype
        )
        self.act_fn = ACT2FN[self.hidden_act]

        #     requires_grad=False
        # )

        #         requires_grad=False
        #     )

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        x = inputs[0]
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        down_proj += x
        return down_proj

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.lshape
        input_data = torch.randn(shape, dtype=self.get_input_dtypes()[0])
        # # 转换为指定数据类型
        if config.dtype in ("float16", "bf16"):
            input_data = input_data.half()
        elif config.dtype == "float32":
            input_data = input_data.float()
        else:
            input_data = input_data.half()
        return [input_data]

    @classmethod
    def create_test_cases(cls) -> List[MLPConfig]:
        test_cases = [
            MLPConfig(
                lshape=[1, 128, 256],
                oshape=[1, 128, 256],
                input_range=2.0,
                hidden_size=256,
                intermediate_size=1024,
                hidden_act="silu",
            ),
            MLPConfig(
                lshape=[1, 16384, 1024],
                oshape=[1, 16384, 1024],
                input_range=1.0,
                hidden_size=1024,
                intermediate_size=4096,
                hidden_act="silu",
            ),
        ]

        # # 添加一些随机测试用例

        #             lshape=[batch, seq_len, in_features],
        #             rshape=[in_features, out_features],
        #         )
        #     )

        return test_cases
