"""Fold constant-only subgraphs (e.g. weight decompression) into their consumers.

LLM exports and NNCF-compressed models do not feed weights to MatMul directly:

* fp16 weights:  ``Constant(f16) -> Convert(f32) -> MatMul``
* int8/int4 weights (NNCF weight compression):
  ``Constant(u8) -> Convert -> Subtract(zero point) -> Multiply(scale) -> MatMul``

In TinyLlama this adds hundreds of nodes, and after ``hide-constants`` the Convert nodes
remain as input-less boxes. This pass finds every node that is computed only from
Constants through "foldable" operations and replaces each such subgraph by a row on the
consumer, e.g. ``[1]: fp16→fp32[2048, 2048]`` or
``[1]: u8→fp32[2048, 2048] (Convert→Subtract→Multiply)``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field

from mgv.graph import Graph
from mgv.graph import display_dtype
from mgv.passes.base import TransformationPass
from mgv.passes.base import register_pass


@dataclass
class FoldConstantSubgraphsOptions:
    #: Operations that are folded when all their inputs are constant.
    op_types: list[str] = field(
        default_factory=lambda: ["Convert", "Subtract", "Multiply", "Reshape", "Transpose", "Unsqueeze", "Squeeze"]
    )
    #: Operation types treated as constants (graph sources).
    constant_types: list[str] = field(default_factory=lambda: ["Constant"])
    #: Also fold Constants that feed a consumer directly (normally left to hide-constants).
    include_plain_constants: bool = False


@register_pass
class FoldConstantSubgraphsPass(TransformationPass):
    """Replaces constant-only subgraphs feeding an operation with a row on that operation.

    Run it before ``hide-constants`` (afterwards the Constants it needs are gone).
    The row shows the stored dtype of the source Constant, the dtype/shape the consumer
    receives and, when more than a plain Convert is involved, the folded operations.
    If one folded output feeds several inputs, each row gets ``(shared: <node id>)``
    with the id of the subgraph's output node.
    """

    name = "fold-constant-subgraphs"
    description = "Fold constant-only chains (e.g. fp16/int8 weight decompression) into the consumers."
    Options = FoldConstantSubgraphsOptions
    options: FoldConstantSubgraphsOptions

    def apply(self, graph: Graph) -> Graph:
        op_types = set(self.options.op_types)
        constant_types = set(self.options.constant_types)
        order = graph.topological_order()

        # One topological sweep marks constant-derived nodes: O(V + E).
        derived: set[int] = set()
        for node_id in order:
            node = graph.node(node_id)
            in_edges = graph.in_edges(node_id)
            is_source = node.op_type in constant_types and not in_edges
            is_folded_op = node.op_type in op_types and in_edges and all(e.src in derived for e in in_edges)
            if is_source or is_folded_op:
                derived.add(node_id)

        frontier = [e for e in graph.edges if e.src in derived and e.dst not in derived]
        if not self.options.include_plain_constants:
            frontier = [e for e in frontier if graph.node(e.src).op_type not in constant_types]

        uses: defaultdict[int, int] = defaultdict(int)
        for edge in frontier:
            uses[edge.src] += 1
        # Trace every source before any edge is removed.
        traces = {src: self._trace_source(graph, src, constant_types) for src in uses}
        never_used = {node_id for node_id in derived if graph.out_degree(node_id) == 0}

        rows: defaultdict[int, list[tuple[int, str]]] = defaultdict(list)
        for edge in frontier:
            stored_dtype, ops = traces[edge.src]
            final_dtype = edge.tensor.dtype
            if stored_dtype is not None and stored_dtype != final_dtype:
                dtype_text = f"{display_dtype(stored_dtype)}→{display_dtype(final_dtype)}"
            else:
                dtype_text = display_dtype(final_dtype)
            row = f"[{edge.dst_port}]: {dtype_text}{edge.tensor.format_shape()}"
            if ops and ops != ["Convert"]:
                row += f" ({'→'.join(ops)})"
            if uses[edge.src] > 1:
                row += f" (shared: {edge.src})"
            rows[edge.dst].append((edge.dst_port, row))
            graph.remove_edge(edge.edge_id)

        # Remove folded nodes that no longer feed anything, consumers before producers.
        # Nodes that had no consumers to begin with are left alone.
        for node_id in reversed(order):
            if node_id in derived and node_id not in never_used and graph.out_degree(node_id) == 0:
                graph.remove_node(node_id)

        for node_id, node_rows in rows.items():
            node_rows.sort(key=lambda item: item[0])
            graph.node(node_id).visual.extra_rows.extend(row for _, row in node_rows)
        return graph

    @staticmethod
    def _trace_source(graph: Graph, node_id: int, constant_types: set[str]) -> tuple[str | None, list[str]]:
        """Follow input port 0 back to the source Constant: (its dtype, ops from source to node)."""
        ops: list[str] = []
        current = node_id
        while graph.node(current).op_type not in constant_types:
            ops.append(graph.node(current).op_type)
            first_input = graph.input_edge(current, 0) or graph.in_edges(current)[0]
            current = first_input.src
        out_edges = graph.out_edges(current)
        stored = out_edges[0].tensor.dtype if out_edges else None
        ops.reverse()
        return stored, ops
