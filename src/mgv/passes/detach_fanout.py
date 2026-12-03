"""Detach tensors with a very large fan-out.

Some tensors are read by almost every block of a model: in TinyLlama the rotary
embedding ``cos``/``sin`` tables, the causal attention mask and the KV-cache ``beam_idx``
feed all 22 decoder layers. Graphviz has to route every one of those edges across the
whole drawing, which buries the main computation flow under long parallel lines (the
same happens in Netron). This pass removes the edges of such tensors and instead writes
a reference row on each consumer and a summary row on the producer, so the data flow
stays fully traceable by node id while the drawing shows the main chain.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field

from mgv.graph import Edge
from mgv.graph import Graph
from mgv.passes.base import PassConfigError
from mgv.passes.base import TransformationPass
from mgv.passes.base import register_pass


@dataclass
class DetachFanoutOptions:
    #: Detach a tensor read by at least this many distinct nodes.
    min_consumers: int = 5
    #: Only detach tensors produced by these operation types (empty = any type).
    producer_types: list[str] = field(default_factory=list)


@register_pass
class DetachHighFanoutPass(TransformationPass):
    """Replaces edges of widely shared tensors by text references.

    For a tensor ``P:out k`` read by at least ``min_consumers`` distinct nodes, each
    consumer gets ``[<in port>]: <dtype>[<shape>] ← <P type> #<P id>:<k>`` and P gets
    ``out <k> → <n> consumers (detached)``. Other edges are untouched.
    """

    name = "detach-high-fanout"
    description = "Replace edges of tensors with many consumers (masks, RoPE tables) by text references."
    Options = DetachFanoutOptions
    options: DetachFanoutOptions

    def validate_options(self) -> None:
        if self.options.min_consumers < 2:
            raise PassConfigError(f"{self.name}: min-consumers must be at least 2")

    def apply(self, graph: Graph) -> Graph:
        producer_types = set(self.options.producer_types)
        by_tensor: defaultdict[tuple[int, int], list[Edge]] = defaultdict(list)
        for edge in graph.edges:
            by_tensor[(edge.src, edge.src_port)].append(edge)

        consumer_rows: defaultdict[int, list[tuple[int, str]]] = defaultdict(list)
        for (src, src_port), edges in by_tensor.items():
            if len({e.dst for e in edges}) < self.options.min_consumers:
                continue
            producer = graph.node(src)
            if producer_types and producer.op_type not in producer_types:
                continue
            for edge in edges:
                ref = f"[{edge.dst_port}]: {edge.tensor} ← {producer.op_type} #{src}:{src_port}"
                consumer_rows[edge.dst].append((edge.dst_port, ref))
                graph.remove_edge(edge.edge_id)
            producer.visual.extra_rows.append(f"out {src_port} → {len(edges)} consumers (detached)")

        for node_id, rows in consumer_rows.items():
            rows.sort(key=lambda item: item[0])
            graph.node(node_id).visual.extra_rows.extend(row for _, row in rows)
        return graph
