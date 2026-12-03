"""Constant hiding pass."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field

from mgv.graph import Graph
from mgv.graph import TensorInfo
from mgv.passes.base import TransformationPass
from mgv.passes.base import register_pass


def format_hidden_input(port: int, tensor: TensorInfo, shared_with: int | None = None) -> str:
    """Row text for a hidden input, e.g. ``[1]: fp32[1024, 768] (shared: 17)``."""
    row = f"[{port}]: {tensor}"
    if shared_with is not None:
        row += f" (shared: {shared_with})"
    return row


@dataclass
class HideConstantsOptions:
    #: Operation types treated as constants.
    constant_types: list[str] = field(default_factory=lambda: ["Constant"])
    #: Consumers of these types keep their Constant inputs visible (e.g. "Reshape").
    keep_for: list[str] = field(default_factory=list)


@register_pass
class HideConstantsPass(TransformationPass):
    """Hides Constant inputs and shows their dtype/shape inside the consuming operations.

    For every connection ``Constant:out -> consumer:in[k]`` the consumer gets a row
    ``[k]: <dtype>[<shape>]`` and the connection is removed. If the Constant feeds more
    than one input (of one or several nodes), every row gets ``(shared: <constant id>)``.
    A Constant node is removed once none of its connections remains visible. Tensor
    values are never read; only the edge metadata is used.
    """

    name = "hide-constants"
    description = "Hide Constant nodes; show their dtype/shape as attributes of the consumers."
    Options = HideConstantsOptions
    options: HideConstantsOptions

    def apply(self, graph: Graph) -> Graph:
        constant_types = set(self.options.constant_types)
        keep_for = set(self.options.keep_for)
        rows: defaultdict[int, list[tuple[int, str]]] = defaultdict(list)

        constants = [node for node in graph.nodes if node.op_type in constant_types]
        for constant in constants:
            out_edges = graph.out_edges(constant.node_id)
            if not out_edges:
                continue  # an unused Constant has nothing to fold into; leave it alone
            shared_with = constant.node_id if len(out_edges) > 1 else None
            for edge in out_edges:
                consumer = graph.node(edge.dst)
                if consumer.op_type in keep_for:
                    continue
                rows[edge.dst].append((edge.dst_port, format_hidden_input(edge.dst_port, edge.tensor, shared_with)))
                graph.remove_edge(edge.edge_id)
            if graph.out_degree(constant.node_id) == 0 and graph.in_degree(constant.node_id) == 0:
                graph.remove_node(constant.node_id)

        for node_id, node_rows in rows.items():
            node_rows.sort(key=lambda item: item[0])
            graph.node(node_id).visual.extra_rows.extend(row for _, row in node_rows)
        return graph
