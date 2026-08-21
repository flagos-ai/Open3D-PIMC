# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This file is a part of the vllm-raisa project.
#
# This project includes works from the vLLM project.
# vLLM
# Copyright 2023 The vLLM team.
# Copyright 2025 The vLLM team.
# Copyright contributors to the vLLM project
# This product is published at
# https://github.com/vllm-project/vllm
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Monkey-patch hooks for routing MXFP4 MoE quantization to Raisa-specific
implementations.

Patches two config classes so FusedMoE layers get ``RaisaMxfp4MoEMethod``
on Raisa hardware:

* ``Mxfp4Config.get_quant_method`` — generic MXFP4 models
* ``DeepseekV4FP8Config.get_quant_method`` — DeepSeek V4 specifically
  (this config extends ``Fp8Config``, not ``Mxfp4Config``)

Usage:
    Call ``apply_raisa_mxfp4_moe_hooks()`` once during plugin registration.
    Call ``remove_raisa_mxfp4_moe_hooks()`` to restore original behavior
    (useful for testing).
"""

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.platforms import current_platform

from .raisa_mxfp4_moe import RaisaMxfp4MoEMethod

logger = init_logger(__name__)

# Saved originals for restore
_original_mxfp4_get_quant_method = Mxfp4Config.get_quant_method
_original_dsv4_get_quant_method = None
_hooks_applied = False


def _is_raisa_platform() -> bool:
    """Check whether the current platform is Raisa."""
    try:
        return (
            current_platform.is_out_of_tree()
            and current_platform.device_name == "raisa"
        )
    except Exception:
        return False


def _make_raisa_method(self, layer, prefix):
    """Replacement get_quant_method — returns RaisaMxfp4MoEMethod for FusedMoE."""
    if isinstance(layer, FusedMoE) and _is_raisa_platform():
        logger.debug_once(
            "RaisaMxfp4MoEMethod: Using Raisa MXFP4 MoE backend for layer %s",
            prefix,
        )
        return RaisaMxfp4MoEMethod(layer.moe_config)

    # Fall through to the correct original
    if type(self) is Mxfp4Config:
        return _original_mxfp4_get_quant_method(self, layer, prefix)
    return _original_dsv4_get_quant_method(self, layer, prefix)


def apply_raisa_mxfp4_moe_hooks() -> None:
    """Install monkey-patches for Raisa MXFP4 MoE backend.

    Idempotent — calling multiple times has no additional effect.
    """
    global _hooks_applied
    if _hooks_applied:
        logger.debug("Raisa MXFP4 MoE hooks already applied, skipping.")
        return
    _hooks_applied = True

    # 1. Patch Mxfp4Config (generic MXFP4 models)
    Mxfp4Config.get_quant_method = _make_raisa_method
    logger.info("Raisa MXFP4 MoE hooks: patched Mxfp4Config.get_quant_method.")

    # 2. Patch DeepseekV4FP8Config (DeepSeek V4).
    #    This config extends Fp8Config, not Mxfp4Config, so it has its own
    #    get_quant_method that directly creates Mxfp4MoEMethod.
    global _original_dsv4_get_quant_method
    try:
        from vllm.model_executor.models.deepseek_v4 import (
            DeepseekV4FP8Config,
        )
        _original_dsv4_get_quant_method = DeepseekV4FP8Config.get_quant_method
        DeepseekV4FP8Config.get_quant_method = _make_raisa_method
        logger.info(
            "Raisa MXFP4 MoE hooks: patched DeepseekV4FP8Config.get_quant_method."
        )
    except ImportError:
        logger.debug(
            "DeepseekV4FP8Config not available — DeepSeek V4 MXFP4 MoE hook skipped."
        )


def remove_raisa_mxfp4_moe_hooks() -> None:
    """Restore original get_quant_method implementations."""
    global _hooks_applied
    _hooks_applied = False

    Mxfp4Config.get_quant_method = _original_mxfp4_get_quant_method

    if _original_dsv4_get_quant_method is not None:
        from vllm.model_executor.models.deepseek_v4 import (
            DeepseekV4FP8Config,
        )
        DeepseekV4FP8Config.get_quant_method = _original_dsv4_get_quant_method

    logger.info("Raisa MXFP4 MoE hooks removed.")
