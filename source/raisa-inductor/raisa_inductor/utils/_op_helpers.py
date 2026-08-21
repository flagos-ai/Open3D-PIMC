# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.

"""Op name / argument helpers used by the graph passes."""

import torch
import torch.fx as fx
from typing import Any


def _target_name_static(t: Any) -> str | None:
    """Extract the base op name without overload suffix.

    ``_c10d_functional.all_reduce.default`` → ``_c10d_functional.all_reduce``
    ``aten._to_copy.default``              → ``aten._to_copy``
    """
    if isinstance(t, torch._ops.OpOverload):
        return str(t).rsplit(".", 1)[0]
    if isinstance(t, torch._ops.OpOverloadPacket):
        return str(t)
    return None


def _get_arg(node: fx.Node, idx: int, kwarg_name: str) -> Any:
    """Get argument from either positional or keyword args.

    After AOTAutograd, some ops pass arguments via ``kwargs`` (e.g.
    ``{dim: -1}``) rather than positionally.  This helper mirrors
    PyTorch inductor's ``get_arg_value`` in ``split_cat.py``.
    """
    if idx < len(node.args):
        return node.args[idx]
    return node.kwargs.get(kwarg_name)
