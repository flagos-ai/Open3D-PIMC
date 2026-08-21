# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pass manager for raisa-inductor graph transformations.

Mirrors PyTorch inductor's ``PatternMatcherPass`` / ``post_grad_passes``
pattern: each pass is a callable ``fn(gm: GraphModule)``.  Logging is
handled inside each pass — the ``PassManager`` only orchestrates cleanup,
DCE, and metadata propagation between passes.
"""

import torch.fx as fx
from torch.fx.passes.fake_tensor_prop import FakeTensorProp
from ..raisa_logger import get_logger
from ..utils import _target_name_static

logger = get_logger(__name__)


class PassManager:
    """Orchestrates a sequence of graph-transformation passes.

    Each pass is a callable ``fn(gm: GraphModule)``.  The manager handles
    no-op removal before passes, and DCE + metadata propagation after.
    """

    def __init__(self, gm: fx.GraphModule):
        self.gm = gm
        self._passes: list[callable] = []

    def add_pass(self, pass_fn: callable) -> None:
        """Register a pass function.

        Signature: ``pass_fn(gm: GraphModule)``
        """
        self._passes.append(pass_fn)

    def run(self) -> None:
        """Run all registered passes.

        Pipeline:
        1. Remove no-op nodes (``_assert_tensor_metadata``, ``detach``)
        2. Apply each registered pass in order
        3. Dead-code elimination
        4. Propagate FakeTensor metadata for newly inserted nodes
        """
        _remove_noop_nodes(self.gm)

        for pass_fn in self._passes:
            try:
                pass_fn(self.gm)
            except Exception:
                logger.warning("%s failed", pass_fn.__name__, exc_info=True)

        self.gm.graph.eliminate_dead_code()
        _eliminate_dead_chains(self.gm)
        _propagate_metadata(self.gm)
        self.gm.recompile()


# ---------------------------------------------------------------------------
# Internal helpers (mirrors current GraphManager methods)
# ---------------------------------------------------------------------------

def _remove_noop_nodes(gm: fx.GraphModule) -> None:
    """Remove no-op / guard nodes that have no data-flow effect.

    Mirrors PyTorch inductor's ``remove_noop_ops`` /
    ``remove_assert_ops`` in ``post_grad.py``.
    """
    for node in list(gm.graph.nodes):
        if node.op != "call_function":
            continue
        name = _target_name_static(node.target)
        if name == "aten._assert_tensor_metadata":
            gm.graph.erase_node(node)
        elif name == "aten.detach":
            node.replace_all_uses_with(node.args[0])
            gm.graph.erase_node(node)


def _propagate_metadata(gm: fx.GraphModule) -> None:
    """Propagate ``meta["val"]`` for newly inserted nodes via
    ``FakeTensorProp``.

    Call this after any pattern that inserts new nodes, because the
    FX importer needs shape metadata to infer result types — without
    it custom ops default to ``!torch.none``.
    """

    try:
        phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
        fi = [ph.meta["val"] for ph in phs if "val" in ph.meta]
        if len(fi) == len(phs):
            FakeTensorProp(gm).propagate(*fi)
    except Exception:
        logger.warning("metadata propagation failed", exc_info=True)


def _eliminate_dead_chains(gm: fx.GraphModule) -> None:
    """Eliminate dead nodes that ``eliminate_dead_code`` misses.

    ``eliminate_dead_code`` relies on ``node.is_impure()`` which may
    conservatively preserve ops like ``broadcast_to``.  This pass is a
    simple reverse-topological sweep that erases every non-placeholder,
    non-output node with zero users.
    """
    for node in reversed(list(gm.graph.nodes)):
        if node.op in ("output", "placeholder"):
            continue
        if len(node.users) == 0:
            gm.graph.erase_node(node)


# ---------------------------------------------------------------------------
# Re-export pass functions for convenience
# ---------------------------------------------------------------------------

from .fusion_pass import apply_fusion_passes  # noqa: E402, F401
from .comm_ops_pass import apply_comm_passes  # noqa: E402, F401