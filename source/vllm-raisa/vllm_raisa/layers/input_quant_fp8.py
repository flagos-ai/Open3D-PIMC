# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
import torch
import torch.nn.functional as F
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8

@QuantFP8.register_oot
class RaisaQuantFP8(QuantFP8):

    def forward_oot(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        scale_ub: torch.Tensor | None = None,
        use_triton: bool = False,
    ):
        x_quant, x_scale = torch.ops.raisa.n3d_act_quant(x,
                                                         block_size=self.group_size,
                                                         round_scale=True) #x_scale must fp8 now
        return x_quant, x_scale

