# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Test utilities for raisa-inductor.

Custom op definitions are imported from ``raisa_inductor.custom_ops``
to avoid duplication with ``torch_mlir.layer.tx_ops``.
"""

import torch
import raisa_inductor.custom_ops  # noqa: F401  — register custom ops


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, dtype, device, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = torch.ones(dim, device=device, dtype=dtype)
        self.weight = torch.nn.Parameter(self.weight, requires_grad=False)

    def forward(self, x):
        return torch.ops.rpu.rms_norm_op(x, self.weight, self.eps)