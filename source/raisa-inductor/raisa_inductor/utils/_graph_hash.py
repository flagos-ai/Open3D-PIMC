# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.

"""Structure hash for FX graphs, ignoring node names."""

import json
import torch
import torch.fx as fx
from typing import Any
from torch.fx.node import _get_qualified_name
from torch._inductor.codecache import sha256_hash


def _graph_structure_hash(gm: fx.GraphModule) -> str:
    """Hash a graph's structure ignoring node *names*.

    The auto-generated node names (arg0_1, arg1_1, getitem, ...) differ between
    two traces of the same computation, so pickling the ``GraphModule`` (which
    embeds node names) would yield different cache keys for identical graphs.
    Here nodes are serialized in topological order and referenced by their
    canonical index instead of their name; ops, targets, arg/kwarg structure,
    and value meta (shape/dtype) are all preserved.
    """
    nodes = list(gm.graph.nodes)
    idx_of: dict[fx.Node, int] = {n: i for i, n in enumerate(nodes)}

    def ref(arg: Any) -> Any:
        if isinstance(arg, fx.Node):
            return ("ref", idx_of[arg])
        if isinstance(arg, (list, tuple)):
            return [ref(a) for a in arg]
        if isinstance(arg, dict):
            return {str(k): ref(v) for k, v in arg.items()}
        return ("val", repr(arg))

    parts: list[dict[str, Any]] = []
    for n in nodes:
        item: dict[str, Any] = {"op": n.op}
        if n.target is not None and n.op == "call_function":
            # op name only — name-independent.
            item["target"] = _get_qualified_name(n.target)
        elif n.target is not None and n.op in ("call_module", "get_attr"):
            item["target"] = str(n.target)
        # placeholders: the target *is* the placeholder name, so skip it —
        # a placeholder is defined by its position + value meta below.
        if n.op != "placeholder":
            item["args"] = ref(n.args)
            item["kwargs"] = ref(n.kwargs)
        val = n.meta.get("val")
        if val is not None and hasattr(val, "shape") and hasattr(val, "dtype"):
            item["meta"] = {
                "shape": [str(s) for s in val.shape],
                "dtype": str(val.dtype),
            }
        parts.append(item)
    serialized = json.dumps(parts, sort_keys=True, default=str)
    return sha256_hash(serialized.encode("utf-8"))
