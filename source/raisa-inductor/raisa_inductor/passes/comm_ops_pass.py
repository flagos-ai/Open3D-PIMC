# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Communication-ops replacement pass.

Replaces ``_c10d_functional.all_reduce`` → ``wait_tensor`` [→ copy] with
``rpu::reduce_sum_op``, and ``_c10d_functional.all_gather_into_tensor`` →
``wait_tensor`` [→ copy] with ``rpu::all_gather_op``.

``apply_comm_passes`` bundles all comm-op patterns into a single
entry point for the ``PassManager``.
"""

import torch.fx as fx
from torch.fx import subgraph_rewriter
from ..raisa_logger import get_logger
from ..utils import _target_name_static
from .patterns import (
    all_reduce_wait_copy_pattern, all_reduce_wait_copy_replacement,
    all_gather_wait_copy_pattern, all_gather_wait_copy_replacement,
    all_gather_wait_pattern, all_gather_wait_replacement,
)

logger = get_logger(__name__)


def replace_all_reduce(gm: fx.GraphModule) -> int:
    """Replace all_reduce + wait_tensor → rpu::reduce_sum_op."""
    count = 0
    for pattern_fn, replace_fn in (
        (all_reduce_wait_copy_pattern, all_reduce_wait_copy_replacement),
    ):
        try:
            matches = subgraph_rewriter.replace_pattern_with_filters(
                gm, pattern_fn, replace_fn
            )
            if matches:
                count += len(matches)
                logger.debug(
                    "replace_all_reduce: %d match(es) with %s",
                    len(matches), pattern_fn.__name__,
                )
        except Exception:
            logger.warning("all_reduce pattern matcher failed", exc_info=True)

    return count


def replace_all_gather(gm: fx.GraphModule) -> int:
    """Replace all_gather_into_tensor + wait_tensor → rpu::all_gather_op.

    Pattern A (concat): all_gather → wait_tensor → copy
    Pattern B (slice):  all_gather → wait_tensor  (core only;
                         slice + copy tails handled in post-processing
                         because N is dynamic)
    """
    count = 0
    _target = _target_name_static

    # Pattern A: concat (full chain, no post-processing)
    try:
        matches_a = subgraph_rewriter.replace_pattern_with_filters(
            gm, all_gather_wait_copy_pattern, all_gather_wait_copy_replacement
        )
        if matches_a:
            count += len(matches_a)
            logger.debug(
                "replace_all_gather concat: %d match(es)", len(matches_a)
            )
    except Exception:
        logger.warning("all_gather concat pattern matcher failed", exc_info=True)

    # Pattern B: slice (core only, post-process slice + copy tails)
    try:
        matches_b = subgraph_rewriter.replace_pattern_with_filters(
            gm, all_gather_wait_pattern, all_gather_wait_replacement
        )
    except Exception:
        logger.warning("all_gather slice pattern matcher failed", exc_info=True)
        return count

    if matches_b:
        count += len(matches_b)
        logger.debug("replace_all_gather slice: %d match(es)", len(matches_b))

        for node in list(gm.graph.nodes):
            if node.op != "call_function" or _target(node.target) != "rpu::all_gather_op":
                continue

            # aten.slice.Tensor is supported by ConvertAtenSliceOp.
            # rpu::split_op is NOT supported, so we keep the slices
            # and just replace any copy users with the slice itself
            # (aten.copy returns the source tensor — semantically equivalent).
            for slice_node in list(node.users):
                if slice_node.op != "call_function" or _target(slice_node.target) != "aten.slice":
                    continue

                for user in list(slice_node.users):
                    if user.op == "call_function" and _target(user.target) in ("aten.copy_", "aten.copy"):
                        user.replace_all_uses_with(slice_node)
                        gm.graph.erase_node(user)

    return count


# ---------------------------------------------------------------------------
# Bundled entry point
# ---------------------------------------------------------------------------

def apply_comm_passes(gm: fx.GraphModule) -> None:
    """Apply all communication-op patterns in order."""
    count = replace_all_reduce(gm)
    count += replace_all_gather(gm)
    if count:
        logger.debug("comm_passes: %d match(es)", count)