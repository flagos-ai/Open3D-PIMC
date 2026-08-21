# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
from vllm.model_executor.kernels.linear import _POSSIBLE_FP8_BLOCK_KERNELS

from vllm.platforms import PlatformEnum

from .fp8_block_scaled_mm_kernel import RaisaFp8BlockScaledMMLinearKernel

_POSSIBLE_FP8_BLOCK_KERNELS[PlatformEnum.OOT] = [RaisaFp8BlockScaledMMLinearKernel]

__all__ = [
    "RaisaFp8BlockScaledMMKernel",
    "_POSSIBLE_FP8_BLOCK_KERNELS"
]
