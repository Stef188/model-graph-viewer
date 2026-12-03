"""Scope-based passes: group or collapse operations that belong to the same module.

Exported models encode the module hierarchy in node names, e.g. TinyLlama's
``__module.model.layers.3.self_attn.q_proj/ov_ext::linear/MatMul``. A regular expression
maps each name to a *scope* (``layers.3``); nodes whose names carry no scope (such as
OpenVINO's auto-named KV-cache helpers ``ReadValue_75301`` / ``Gather_74824``) can be
*absorbed* into the scope of their neighbours.

* ``group-scopes`` draws each scope as a Graphviz cluster (the graph is unchanged).
* ``collapse-scopes`` replaces each scope by one summary node, so a 22-layer decoder
  becomes a readable chain of 22 boxes while every external connection (with its port
  and tensor metadata) is kept.
"""

from __future__ import annotations

import re
from collections import Counter
from collections import deque
from collections.abc import Hashable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeVar

from mgv.graph import Graph
from mgv.passes.base import PassConfigError
from mgv.passes.base import TransformationPass
from mgv.passes.base import register_pass

DEFAULT_SCOPE_PATTERN = r"layers\.\d+"
# OpenVINO names nodes it creates itself "<Type>_<number>"; those carry no module scope.
DEFAULT_ABSORB_PATTERN = r"[A-Za-z]+_\d+"
COLLAPSED_FILL_COLOR = "#B2DFDB"

V = TypeVar("V", bound=Hashable)


def _compile(pattern: str, option: str, pass_name: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise PassConfigError(f"{pass_name}: invalid regular expression for {option}: {exc}") from None


def assign_scopes(
    graph: Graph,
    pattern: re.Pattern[str],
    absorb_pattern: re.Pattern[str] | None = None,
) -> dict[int, str]:
    """Map node ids to scope names.

    A node's scope is the first match of ``pattern`` in its name (group 1 if the pattern
    has a group, else the whole match). If ``absorb_pattern`` is given, unscoped nodes
    whose names fully match it join a scope when all their consumers, or else all their
    producers, are in that one scope; this repeats until nothing changes (worklist,
    roughly O(V + E)). Model inputs and outputs are never absorbed.
    """
    scopes: dict[int, str] = {}
    for node in graph.nodes:
        match = pattern.search(node.name)
        if match:
            scopes[node.node_id] = match.group(1) if pattern.groups else match.group(0)
    if absorb_pattern is None:
        return scopes

    def candidate(node_id: int) -> bool:
        return (
            node_id not in scopes
            and not graph.is_input(node_id)
            and not graph.is_output(node_id)
            and absorb_pattern.fullmatch(graph.node(node_id).name) is not None
        )

    def common_scope(neighbours: list[int]) -> str | None:
        if not neighbours:
            return None
        first = scopes.get(neighbours[0])
        if first is None:
            return None
        return first if all(scopes.get(n) == first for n in neighbours) else None

    queue = deque(nid for nid in graph.node_ids() if candidate(nid))
    queued = set(queue)
    while queue:
        node_id = queue.popleft()
        queued.discard(node_id)
        if not candidate(node_id):
            continue
        scope = common_scope(graph.successors(node_id)) or common_scope(graph.predecessors(node_id))
        if scope is None:
            continue
        scopes[node_id] = scope
        for neighbour in graph.predecessors(node_id) + graph.successors(node_id):
            if neighbour not in queued and candidate(neighbour):
                queue.append(neighbour)
                queued.add(neighbour)
    return scopes


@dataclass
class ScopeOptions:
    #: Regular expression extracting the scope from a node name (group 1 or whole match).
    pattern: str = DEFAULT_SCOPE_PATTERN
    #: Absorb unscoped helper nodes into the scope of their neighbours.
    absorb: bool = True
    #: Names of nodes that may be absorbed (full match).
    absorb_pattern: str = DEFAULT_ABSORB_PATTERN


@register_pass
class GroupScopesPass(TransformationPass):
    """Assigns each node to a visual group (rendered as a cluster) by its scope."""

    name = "group-scopes"
    description = "Draw operations of the same scope (e.g. decoder layer) inside one cluster."
    Options = ScopeOptions
    options: ScopeOptions

    def validate_options(self) -> None:
        self._pattern = _compile(self.options.pattern, "pattern", self.name)
        self._absorb = (
            _compile(self.options.absorb_pattern, "absorb-pattern", self.name) if self.options.absorb else None
        )

    def apply(self, graph: Graph) -> Graph:
        for node_id, scope in assign_scopes(graph, self._pattern, self._absorb).items():
            graph.node(node_id).visual.group = scope
        return graph


@dataclass
class CollapseScopesOptions(ScopeOptions):
    #: Scopes with fewer nodes than this are left expanded.
    min_nodes: int = 2
    #: Number of most frequent operation types listed on a collapsed node.
    top_op_types: int = 4


@register_pass
class CollapseScopesPass(TransformationPass):
    """Collapses every scope into a single node that summarises its contents.

    External connections are kept with their tensor metadata; input/output ports of the
    new node are numbered as described in :meth:`Graph.collapse`. To keep the graph
    acyclic, a scope is extended by the unscoped nodes lying on paths that leave and
    re-enter it (its convex hull); scopes that would form a cycle with each other are
    left expanded and listed in ``skipped``. Linear time (see :meth:`_plan_groups`).
    A collapsed node keeps the highlight of any highlighted member.
    """

    name = "collapse-scopes"
    description = "Collapse each scope (e.g. decoder layer) into one summary node."
    Options = CollapseScopesOptions
    options: CollapseScopesOptions

    def validate_options(self) -> None:
        self._pattern = _compile(self.options.pattern, "pattern", self.name)
        self._absorb = (
            _compile(self.options.absorb_pattern, "absorb-pattern", self.name) if self.options.absorb else None
        )
        if self.options.min_nodes < 1:
            raise PassConfigError(f"{self.name}: min-nodes must be at least 1")
        #: Scopes left expanded by the last apply() because collapsing was unsafe.
        self.skipped: list[str] = []

    def apply(self, graph: Graph) -> Graph:
        self.skipped = []
        groups = self._plan_groups(graph, assign_scopes(graph, self._pattern, self._absorb))
        for scope, members in groups.items():
            summary = self._summary(graph, members)
            highlight = next(
                (graph.node(n).visual.border_color for n in members if graph.node(n).visual.border_color), None
            )
            new_node = graph.collapse(members, scope, scope, summary)
            new_node.visual.border_color = highlight
            new_node.visual.fill_color = COLLAPSED_FILL_COLOR
            new_node.visual.tags["collapsed_nodes"] = str(len(members))
        return graph

    def _plan_groups(self, graph: Graph, scopes: dict[int, str]) -> dict[str, list[int]]:
        """Decide the final member list of every scope so that collapsing keeps the graph acyclic.

        All scopes are contracted at once into a quotient graph and its strongly connected
        components are computed. A component with one scope plus unscoped nodes means
        those nodes lie on paths that leave and re-enter the scope: they are absorbed
        (this is the scope's convex hull). A component with several scopes would become
        a cycle: those scopes are left expanded and the check is repeated. Each round is
        O(V + E); usually one round suffices.
        """
        sizes = Counter(scopes.values())
        group_of = {nid: scope for nid, scope in scopes.items() if sizes[scope] >= self.options.min_nodes}
        while True:
            # Quotient graph: a scope is one vertex (its name), any other node is its id.
            adjacency: dict[int | str, set[int | str]] = {}
            for node_id in graph.node_ids():
                adjacency.setdefault(group_of.get(node_id, node_id), set())
            for edge in graph.edges:
                src, dst = group_of.get(edge.src, edge.src), group_of.get(edge.dst, edge.dst)
                if src != dst:
                    adjacency[src].add(dst)

            conflicting: set[str] = set()
            absorbed: dict[int, str] = {}
            for component in strongly_connected_components(adjacency):
                if len(component) < 2:
                    continue
                component_scopes = [k for k in component if isinstance(k, str)]
                if len(component_scopes) == 1:
                    absorbed.update({k: component_scopes[0] for k in component if isinstance(k, int)})
                elif component_scopes:
                    conflicting.update(component_scopes)
            if not conflicting:
                group_of.update(absorbed)
                break
            self.skipped.extend(sorted(conflicting))
            group_of = {nid: scope for nid, scope in group_of.items() if scope not in conflicting}

        groups: dict[str, list[int]] = {}
        for node_id in sorted(group_of):  # ids follow model order -> stable port numbering
            groups.setdefault(group_of[node_id], []).append(node_id)
        return groups

    def _summary(self, graph: Graph, members: list[int]) -> dict[str, str]:
        counts = Counter(graph.node(n).op_type for n in members)
        top = ", ".join(f"{count} {op}" for op, count in counts.most_common(self.options.top_op_types))
        if len(counts) > self.options.top_op_types:
            top += ", …"
        summary = {"ops": f"{len(members)} ({top})"}
        hidden = sum(len(graph.node(n).visual.extra_rows) for n in members)
        if hidden:
            summary["hidden inputs"] = str(hidden)
        return summary


def strongly_connected_components(adjacency: Mapping[V, set[V]]) -> list[list[V]]:
    """Tarjan's algorithm, iterative (no recursion limit on deep graphs). O(V + E)."""
    index_of: dict[V, int] = {}
    low: dict[V, int] = {}
    on_stack: set[V] = set()
    stack: list[V] = []
    components: list[list[V]] = []
    counter = 0
    for root in adjacency:
        if root in index_of:
            continue
        work = [(root, iter(adjacency[root]))]
        index_of[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            vertex, neighbours = work[-1]
            advanced = False
            for nxt in neighbours:
                if nxt not in index_of:
                    index_of[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(adjacency[nxt])))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[vertex] = min(low[vertex], index_of[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[vertex])
            if low[vertex] == index_of[vertex]:
                component = []
                while True:
                    item = stack.pop()
                    on_stack.discard(item)
                    component.append(item)
                    if item == vertex:
                        break
                components.append(component)
    return components


__all__ = [
    "CollapseScopesPass",
    "GroupScopesPass",
    "assign_scopes",
    "strongly_connected_components",
]
