# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Subgraph merge pass.

Merges consecutive eager + trivial subgraphs into a single subgraph
to reduce the total subgraph count.  Runs during ``split()``, after
subgraph IDs are assigned but before ``split_module``.

Logic extracted from ``graph_manager._merge_empty_only_subgraphs``.
"""

from collections import defaultdict
import torch
import torch.fx as fx

from ..raisa_logger import get_logger

logger = get_logger(__name__)

_METADATA_ONLY_OPS = frozenset({
    "aten.view", "aten.reshape", "aten._reshape_alias",
    "aten.unsqueeze", "aten.squeeze", "aten.detach", 
    "aten.select", "aten.slice",
    "aten.transpose", "aten.t", "aten.permute",
    "aten.alias", "aten.as_strided",
})


def merge_trivial_subgraphs(
    node_to_subgraph_id: dict[fx.Node, int],
    split_op_graphs: list[int],
    eager_graphs: list[int] | None = None,
) -> None:
    """Merge consecutive eager + trivial subgraphs into one.

    ┌─────────┐  ┌────┐ ┌────┐  ┌─────────┐  ┌─────────┐
    │ eager A │→ │ T1 │→│ T2 │→ │ eager B │→ │ eager C │
    └─────────┘  └────┘ └────┘  └─────────┘  └─────────┘
                    ↓ merge all into one
    ┌──────────────────────────────────────────────────┐
    │        eagerA + T1 + T2 + eagerB + eagerC        │
    └──────────────────────────────────────────────────┘

    A run starts at an eager (splitting-op) subgraph and continues
    through subsequent eager + trivial subgraphs.  Stops when a
    non-trivial, non-eager (real compute) subgraph is hit.
    """

    nodes_by_subgraph_id: dict[int, list[fx.Node]] = defaultdict(list)
    for node, sg_id in node_to_subgraph_id.items():
        nodes_by_subgraph_id[sg_id].append(node)

    max_sg = max(node_to_subgraph_id.values(), default=-1)
    eager_set = set(eager_graphs)

    i = 0
    merged_count = 0
    while i <= max_sg:
        if i not in eager_set:
            i += 1
            continue

        run = [i]
        j = i + 1
        while j <= max_sg:
            nodes = nodes_by_subgraph_id.get(j, [])
            if j in eager_set or (nodes and _is_trivial_subgraph(nodes)):
                run.append(j)
            else:
                break
            j += 1

        if len(run) > 1:
            _merge_run(run, node_to_subgraph_id)
            merged_count += len(run) - 1

        i = j + 1 if j <= max_sg else j

    if merged_count:
        _renumber_subgraph_ids(node_to_subgraph_id, split_op_graphs, eager_graphs)
        logger.debug("merge_trivial_subgraphs: merged %d subgraph(s)", merged_count)


def _renumber_subgraph_ids(
    node_to_subgraph_id: dict[fx.Node, int],
    split_op_graphs: list[int],
    eager_graphs: list[int] | None = None,
) -> None:
    """Re-number subgraph IDs sequentially after merges leave gaps."""
    used_ids = set(node_to_subgraph_id.values())
    if not used_ids:
        return
    max_used = max(used_ids)
    # Build mapping covering all IDs 0..max_used (including empty ones
    # that were merged away).  Empty IDs get the same new ID as the
    # next-lower non-empty ID.
    sorted_used = sorted(used_ids)
    old_to_new: dict[int, int] = {}
    new_id = 0
    for old_id in sorted_used:
        old_to_new[old_id] = new_id
        new_id += 1
    # Fill gaps: map each empty old_id to the previous non-empty ID's new value
    last_new = 0
    for old_id in range(max_used + 1):
        if old_id in old_to_new:
            last_new = old_to_new[old_id]
        else:
            old_to_new[old_id] = last_new

    if all(k == v for k, v in old_to_new.items()):
        return  # already sequential

    for node in list(node_to_subgraph_id):
        node_to_subgraph_id[node] = old_to_new[node_to_subgraph_id[node]]

    split_op_graphs[:] = list(dict.fromkeys(old_to_new[sg] for sg in split_op_graphs))
    if eager_graphs is not None:
        eager_graphs[:] = list(dict.fromkeys(old_to_new[sg] for sg in eager_graphs))


def _merge_run(
    sg_ids: list[int],
    node_to_subgraph_id: dict[fx.Node, int],
) -> None:
    """Merge all subgraphs in *sg_ids* into the first one."""
    target = sg_ids[0]
    for sg_id in sg_ids[1:]:
        for node, assigned in list(node_to_subgraph_id.items()):
            if assigned == sg_id:
                node_to_subgraph_id[node] = target


def _is_trivial_subgraph(nodes: list[fx.Node]) -> bool:
    """Return True if every call_function node is empty-allocation
    or metadata-only (no real computation)."""
    call_nodes = [n for n in nodes if n.op == "call_function"]
    if not call_nodes:
        return True
    return all(
        _is_empty_alloc(n) or _is_metadata_only(n)
        for n in call_nodes
    )


def _is_empty_alloc(node: fx.Node) -> bool:
    """True for ``empty`` / ``empty_like`` / ``empty_strided`` nodes."""
    if node.op == "call_method":
        return node.target == "new_empty"
    if node.op != "call_function":
        return False
    target = node.target
    if target in (torch.empty, torch.empty_like, torch.empty_strided):
        return True
    name = str(target).rsplit(".", 1)[0]
    return name.startswith("aten.empty") or name.startswith("aten.new_empty")


def _is_metadata_only(node: fx.Node) -> bool:
    """True if *node* only changes tensor shape/stride/layout."""
    if node.op != "call_function":
        return False
    name = str(node.target).rsplit(".", 1)[0] if "." in str(node.target) else str(node.target)
    return name in _METADATA_ONLY_OPS