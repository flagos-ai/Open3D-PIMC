import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
import torch.nn as nn
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
from typing import List, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict, fields


@dataclass
class LayerNormOpConfig(BaseOpConfig):
    # input shape: [head_num, seq_len, head_dim]
    ishape: List[int]
    # normalized_shape: [head_dim]
    normalized_shape: Union[int, List[int], torch.Size]
    # data type
    seed: int = 0


class TestLayerNorm(BaseTestOp):
    CONFIG_CLS = LayerNormOpConfig

    def __init__(self, config, show=False):
        super().__init__(config, show)
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bf16": torch.bfloat16,
        }
        # target_dtype = dtype_map.get(config.dtype, torch.float16)
        self.layernorm = nn.LayerNorm(
            config.normalized_shape, eps=9.99999997e-7, dtype=torch.bfloat16
        )
        # 默认的是使用nn中的随机构造的weight和bias
        self.layernorm.weight = self.layernorm.weight.to(torch.bfloat16)
        self.layernorm.bias = self.layernorm.bias.to(torch.bfloat16)
        # 使用图中的权重及bias数据来构造单算子测试用例

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        shape = config.ishape
        input_data = torch.randn(shape, dtype=torch.bfloat16)
        # 可以通过读取vllm-gpu模型运行到该算子前保存的pt文件作为输入
        # 可以通过读取cmodel模型运行到该算子前保存的bin文件作为输入
        return [input_data]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        input_tensor = inputs[0]
        return self.layernorm(input_tensor)

    @classmethod
    def create_test_cases(cls) -> List[LayerNormOpConfig]:
        head_num = 8
        head_dim = 128
        seq_len = 40

        test_cases = [
            LayerNormOpConfig(
                ishape=[head_num, seq_len, head_dim],
                normalized_shape=[head_dim],
            ),
            LayerNormOpConfig(
                ishape=[8160, 1, 1152],
                normalized_shape=[1152],
            ),
        ]
        return test_cases
