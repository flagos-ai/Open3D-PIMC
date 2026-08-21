# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
from typing import Optional, Union

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.layernorm import RMSNorm

import os

from vllm_raisa.dumper import dump_output
enable_n3d = int(os.getenv("ENABLE_N3D", "0"))


# Register CustomRMSNorm to RAISA
@RMSNorm.register_oot
class RaisaRMSNorm(RMSNorm):
    @dump_output
    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            x = x + residual
            residual = x

        hidden_size = x.shape[-1]
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"Expected hidden_size to be "
                f"{self.hidden_size}, but found: {hidden_size}")

        if self.variance_size_override is None:
            x_var = x
        else:
            if hidden_size < self.variance_size_override:
                raise ValueError(
                    "Expected hidden_size to be at least "
                    f"{self.variance_size_override}, but found: {hidden_size}")
            x_var = x[:, :, :self.variance_size_override]

        weight = self.weight.data if self.has_weight else self.weight
        x = F.rms_norm(
            x_var,
            normalized_shape=(x.shape[-1],),
            weight=weight,
            eps=self.variance_epsilon)

        if residual is None:
            return x
        return x, residual
