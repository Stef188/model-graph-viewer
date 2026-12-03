"""Node highlighting pass."""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field

from mgv.graph import Graph
from mgv.passes.base import PassConfigError
from mgv.passes.base import TransformationPass
from mgv.passes.base import register_pass


@dataclass
class HighlightOptions:
    #: Node names to highlight (all nodes sharing a name are highlighted).
    names: list[str] = field(default_factory=list)
    #: Border color (any Graphviz/SVG color).
    color: str = "red"
    #: Treat names as regular expressions (full match) instead of exact names.
    regex: bool = False


@register_pass
class HighlightNodesPass(TransformationPass):
    """Sets the border color of nodes whose names match the given list."""

    name = "highlight"
    description = "Highlight nodes by name (red border by default)."
    Options = HighlightOptions
    options: HighlightOptions

    def validate_options(self) -> None:
        if not self.options.color:
            raise PassConfigError("highlight: color must not be empty")
        if self.options.regex:
            try:
                self._patterns = [re.compile(p) for p in self.options.names]
            except re.error as exc:
                raise PassConfigError(f"highlight: invalid regular expression: {exc}") from None
        #: Names/patterns that matched no node in the last apply() call.
        self.unmatched: list[str] = []

    def apply(self, graph: Graph) -> Graph:
        self.unmatched = []
        if self.options.regex:
            matched_patterns: set[int] = set()
            for node in graph.nodes:
                hits = {i for i, pattern in enumerate(self._patterns) if pattern.fullmatch(node.name)}
                if hits:
                    node.visual.border_color = self.options.color
                    matched_patterns |= hits
            self.unmatched = [p for i, p in enumerate(self.options.names) if i not in matched_patterns]
            return graph

        # Exact names use the graph's name index: O(number of names), not O(V).
        for name in self.options.names:
            nodes = graph.nodes_by_name(name)
            if not nodes:
                self.unmatched.append(name)
            for node in nodes:
                node.visual.border_color = self.options.color
        return graph
