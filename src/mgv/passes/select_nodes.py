"""Keep only a region of the graph (e.g. one decoder layer) plus some context."""

from __future__ import annotations

import re
from dataclasses import dataclass

from mgv.graph import Graph
from mgv.passes.base import PassConfigError
from mgv.passes.base import TransformationPass
from mgv.passes.base import register_pass

CONTEXT_FILL_COLOR = "#F5F5F5"


@dataclass
class SelectNodesOptions:
    #: Regular expression searched in node names; matching nodes are kept.
    pattern: str = ""
    #: Also keep nodes up to this many edges away from a matching node (drawn greyed out).
    context: int = 1


@register_pass
class SelectNodesPass(TransformationPass):
    """Removes every node that neither matches ``pattern`` nor is within ``context`` hops of one.

    Useful to inspect one block of a large model in full detail, e.g.
    ``--select-nodes-pattern "layers\\.0\\."``. Context nodes get a grey fill so the region
    boundary is visible. Run it first: later passes then work on a much smaller graph.
    """

    name = "select-nodes"
    description = "Keep only nodes whose names match a regex (plus N hops of context)."
    Options = SelectNodesOptions
    options: SelectNodesOptions

    def validate_options(self) -> None:
        if not self.options.pattern:
            raise PassConfigError(f"{self.name}: pattern is required")
        try:
            self._pattern = re.compile(self.options.pattern)
        except re.error as exc:
            raise PassConfigError(f"{self.name}: invalid regular expression: {exc}") from None
        if self.options.context < 0:
            raise PassConfigError(f"{self.name}: context must be >= 0")

    def apply(self, graph: Graph) -> Graph:
        selected = {n.node_id for n in graph.nodes if self._pattern.search(n.name)}
        keep = set(selected)
        frontier = set(selected)
        for _ in range(self.options.context):  # breadth-first, one hop per round
            next_frontier: set[int] = set()
            for node_id in frontier:
                for neighbour in graph.predecessors(node_id) + graph.successors(node_id):
                    if neighbour not in keep:
                        next_frontier.add(neighbour)
            keep |= next_frontier
            frontier = next_frontier
        for node_id in [n for n in graph.node_ids() if n not in keep]:
            graph.remove_node(node_id)
        for node_id in keep - selected:
            graph.node(node_id).visual.fill_color = CONTEXT_FILL_COLOR
        return graph
