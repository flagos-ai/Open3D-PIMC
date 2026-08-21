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
Raisa quantization backends.

Provides Raisa-specific implementations for:

* ``raisa_mxfp4_moe``   — MXFP4 MoE backend (RaisaMxfp4MoEMethod)
* ``raisa_mxfp4_hook``  — Monkey-patches to inject the custom MoE method
* ``kernels``           — Low-level kernel implementations (FP8 block-scaled MM, etc.)

The MXFP4 MoE hooks are applied via
:func:`RaisaPlatform.pre_register_and_update` (called during platform
initialization) so that FusedMoE layers in MXFP4-quantized models
automatically use RaisaMxfp4MoEMethod when running on Raisa hardware.
"""

__all__ = [
    "RaisaMxfp4MoEMethod",
    "RaisaMxfp4MoEExperts",
    "apply_raisa_mxfp4_moe_hooks",
    "remove_raisa_mxfp4_moe_hooks",
]
