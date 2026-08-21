# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Graph fusion passes.

Operator-level fusion / replacement patterns that run on the normalized
FX graph before splitting and lowering.  Each function takes a
``GraphModule`` and returns the number of matches.

``apply_fusion_passes`` bundles all fusion patterns into a single
entry point for the ``PassManager``.
"""

import torch
import torch.fx as fx
import operator
from typing import Any
from torch.fx import subgraph_rewriter

from ..raisa_logger import get_logger
from ..utils import _target_name_static, _get_arg
from .patterns import (
    rms_norm_no_res_pattern, rms_norm_no_res_replacement,
    rms_norm_with_res_pattern, rms_norm_with_res_replacement,
    rms_norm_not_ret_res_pattern, rms_norm_not_ret_res_replacement,
    index_select_pattern, index_select_replacement,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# aten.index_select → rpu.gather_cache_op
# ---------------------------------------------------------------------------

def fuse_index_select(gm: fx.GraphModule):
    """Replace ``aten.index_select`` with ``rpu.gather_cache_op``."""
    count = 0
    for pattern_fn, replace_fn in (
        (index_select_pattern, index_select_replacement),
    ):
        try:
            matches = subgraph_rewriter.replace_pattern_with_filters(
                gm, pattern_fn, replace_fn
            )
            count += len(matches)
        except Exception:
            logger.warning("index_select pattern matcher failed", exc_info=True)

    if count:
        logger.debug("fuse_index_select: %d match(es)", count)


# ---------------------------------------------------------------------------
# aten._to_copy → aten.to.dtype
# ---------------------------------------------------------------------------

def fuse_to_copy_to_dtype(gm: fx.GraphModule) -> int:
    """Replace ``aten._to_copy`` with ``aten.to.dtype``.

    After AOTAutograd decomposition, ``aten._to_copy`` gets decomposed
    into ``aten.to.dtype`` + helper ops (broadcast_to, ListConstruct,
    constant.int).  The helpers are dead code in the FX graph but the
    importer cannot eliminate them, causing legalization failures.
    Re-fusing them back into a single ``aten._to_copy`` node removes
    the entire dead chain.
    """
    count = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_function":
            continue
        name = _target_name_static(node.target)
        if name != "aten._to_copy":
            continue

        # args: (self, dtype, non_blocking, copy, memory_format)
        # dtype may be positional (args[1]) or keyword (kwargs["dtype"])
        tensor = _get_arg(node, 0, "self")
        dtype = _get_arg(node, 1, "dtype")
        if dtype is None:
            continue

        with gm.graph.inserting_before(node):
            to_node = gm.graph.call_function(
                torch.ops.aten.to.dtype,
                args=(tensor, dtype),
            )
            for key in ("tensor_meta", "val"):
                if key in node.meta:
                    to_node.meta[key] = node.meta[key]

        node.replace_all_uses_with(to_node)
        gm.graph.erase_node(node)
        count += 1

    if count:
        logger.debug("fuse_to_copy_to_dtype: %d match(es)", count)

    return count


# ---------------------------------------------------------------------------
# RMSNorm fusion
# ---------------------------------------------------------------------------

def fuse_rms_norm(gm: fx.GraphModule):
    """Fuse RMSNorm patterns via ``torch.fx.subgraph_rewriter``.

    Uses ``replace_pattern_with_filters`` to match both the no-residual
    and with-residual variants and replace them with
    ``rpu::rms_norm_op``.
    """
    count = 0
    for pattern_fn, replace_fn in (
        (rms_norm_no_res_pattern, rms_norm_no_res_replacement),
        (rms_norm_with_res_pattern, rms_norm_with_res_replacement),
        (rms_norm_not_ret_res_pattern, rms_norm_not_ret_res_replacement),
    ):
        try:
            matches = subgraph_rewriter.replace_pattern_with_filters(
                gm, pattern_fn, replace_fn
            )
            count += len(matches)
        except Exception:
            logger.warning("rms_norm pattern matcher failed", exc_info=True)

    if count:
        logger.debug("fuse_rms_norm: %d match(es)", count)


# ---------------------------------------------------------------------------
# Split-ops → aten.slice.Tensor
# ---------------------------------------------------------------------------

def fuse_split_with_sizes(gm: fx.GraphModule):
    """Replace ``split.Tensor`` / ``split_with_sizes`` + ``getitem``
    with ``aten.slice.Tensor`` ops.

    The TorchToTx8be converter only supports ``aten.slice.Tensor``
    (ConvertAtenSliceOp) — NOT ``aten.split_with_sizes``,
    ``aten.split.Tensor``, or ``rpu::split_op``.  This pattern must
    run BEFORE the graph reaches the converter so that every split
    is lowered to a supported op.
    """
    count = 0

    def _to_int(val: Any) -> int | None:
        if isinstance(val, int):
            return val
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    for node in list(gm.graph.nodes):
        if node.op != "call_function":
            continue
        name = _target_name_static(node.target)
        if name not in ("aten.split_with_sizes", "aten.split"):
            continue

        tensor = _get_arg(node, 0, "tensor")
        dim = _to_int(_get_arg(node, 2, "dim")) or 0
        if dim is None:
            continue

        if dim < 0 and isinstance(tensor, fx.Node) and "val" in tensor.meta:
            val = tensor.meta["val"]
            if hasattr(val, "dim"):
                dim += val.dim()

        if name == "aten.split_with_sizes":
            sizes_raw = _get_arg(node, 1, "split_size_or_sections")
            if not isinstance(sizes_raw, (list, tuple)):
                continue
            sizes = [_to_int(s) for s in sizes_raw]
            if any(s is None for s in sizes):
                continue
        else:
            split_size = _to_int(_get_arg(node, 1, "split_size_or_sections"))
            if split_size is None:
                continue
            if isinstance(tensor, fx.Node):
                val = tensor.meta.get("val")
                if val is not None and hasattr(val, "shape"):
                    if 0 <= dim < len(val.shape):
                        dim_size = val.shape[dim]
                    else:
                        continue
                else:
                    continue
            else:
                continue
            sizes = []
            for start in range(0, dim_size, split_size):
                sizes.append(min(split_size, dim_size - start))

        getitems = [u for u in node.users
                    if u.op == "call_function" and u.target is operator.getitem]
        if not getitems:
            continue

        for gi in getitems:
            idx = _to_int(gi.args[1])
            if idx is None or idx >= len(sizes):
                continue
            start = sum(sizes[:idx])
            end = start + sizes[idx]

            with gm.graph.inserting_before(gi):
                sl = gm.graph.call_function(
                    torch.ops.aten.slice.Tensor,
                    args=(tensor, dim, start, end),
                )
                for key in ("tensor_meta", "val"):
                    if key in gi.meta:
                        sl.meta[key] = gi.meta[key]

            gi.replace_all_uses_with(sl)
            gm.graph.erase_node(gi)

        gm.graph.erase_node(node)
        count += 1

    if count:
        logger.debug("fuse_split_with_sizes: %d match(es)", count)


# ---------------------------------------------------------------------------
# Bundled entry point
# ---------------------------------------------------------------------------

def apply_fusion_passes(gm: fx.GraphModule) -> None:
    """Apply all fusion patterns in order.
       Note: use replace_pattern_with_filters will encounter lack of 
       metadata bug, passes should follow this order to avoid bug
    """
    fuse_rms_norm(gm)
    fuse_split_with_sizes(gm)
    fuse_to_copy_to_dtype(gm)
    fuse_index_select(gm)