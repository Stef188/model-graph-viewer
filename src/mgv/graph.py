"""Framework-independent intermediate graph representation.

The graph is a directed multigraph whose edges connect *ports*: an edge goes from
output port ``src_port`` of node ``src`` to input port ``dst_port`` of node ``dst``.
Several edges may connect the same pair of nodes (e.g. ``Split.out0 -> Add.in1`` and
``Split.out1 -> Add.in0``), and one output port may feed many consumers, but each input
port receives at most one edge.

All lookups used by transformation passes are O(1) (or O(degree)): nodes and edges are
stored in dicts keyed by integer ids and every node keeps the ids of its incoming and
outgoing edges. A name index makes lookup by (possibly duplicated) node name cheap.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field

# A dimension is either a known size (int) or a textual description of an unknown or
# bounded size, e.g. "?" or "1..512".
Dimension = int | str


# Display names for floating point element types ("f32" -> "fp32"); other types
# (i64, u8, boolean, bf16, ...) are shown as they are.
_DTYPE_DISPLAY_NAMES = {"f16": "fp16", "f32": "fp32", "f64": "fp64"}


def display_dtype(dtype: str | None) -> str:
    """Human-readable element type; "?" when unknown."""
    if dtype is None:
        return "?"
    return _DTYPE_DISPLAY_NAMES.get(dtype, dtype)


class GraphError(Exception):
    """Raised when an operation would make the graph inconsistent."""


@dataclass(frozen=True)
class TensorInfo:
    """Metadata of the tensor flowing along an edge.

    ``dtype=None`` means the element type is unknown. ``shape=None`` means the rank is
    unknown (fully dynamic shape); an empty tuple is a scalar.
    """

    dtype: str | None = None
    shape: tuple[Dimension, ...] | None = None

    @property
    def is_static(self) -> bool:
        return self.shape is not None and all(isinstance(d, int) for d in self.shape)

    def format_shape(self) -> str:
        if self.shape is None:
            return "[...]"
        return "[" + ", ".join(str(d) for d in self.shape) + "]"

    def __str__(self) -> str:
        return f"{display_dtype(self.dtype)}{self.format_shape()}"


UNKNOWN_TENSOR = TensorInfo()


@dataclass
class VisualMetadata:
    """Hints for renderers, produced by transformation passes.

    Renderers are free to ignore hints they do not support; unset values mean
    "use the renderer default".
    """

    border_color: str | None = None
    fill_color: str | None = None
    # Extra text lines shown inside the node, in order (e.g. hidden Constant inputs).
    extra_rows: list[str] = field(default_factory=list)
    # Name of a visual group (rendered as a cluster); None means no group.
    group: str | None = None
    # Free-form flags/values for custom passes and renderers.
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class Node:
    """An operation in the graph. ``node_id`` is unique; ``name`` need not be."""

    node_id: int
    name: str
    op_type: str
    attributes: dict[str, str] = field(default_factory=dict)
    visual: VisualMetadata = field(default_factory=VisualMetadata)
    # Ids of incident edges, maintained by Graph. dicts are used as ordered sets so that
    # iteration order is deterministic (insertion order).
    _in_edges: dict[int, None] = field(default_factory=dict, repr=False)
    _out_edges: dict[int, None] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class Edge:
    """A connection from ``src``'s output port ``src_port`` to ``dst``'s input port ``dst_port``."""

    edge_id: int
    src: int
    src_port: int
    dst: int
    dst_port: int
    tensor: TensorInfo = UNKNOWN_TENSOR


class Graph:
    """Mutable directed multigraph of operations connected port-to-port."""

    def __init__(self, name: str = "graph") -> None:
        self.name = name
        self._nodes: dict[int, Node] = {}
        self._edges: dict[int, Edge] = {}
        self._name_index: dict[str, dict[int, None]] = {}
        # (dst, dst_port) -> edge_id: an input port has at most one producer.
        self._input_port_index: dict[tuple[int, int], int] = {}
        self._inputs: dict[int, None] = {}
        self._outputs: dict[int, None] = {}
        self._next_node_id = 0
        self._next_edge_id = 0
        self.metadata: dict[str, str] = {}

    # ------------------------------------------------------------------ nodes
    def add_node(
        self,
        name: str,
        op_type: str,
        attributes: dict[str, str] | None = None,
        *,
        node_id: int | None = None,
    ) -> Node:
        """Create a node. Ids are allocated automatically unless ``node_id`` is given."""
        if node_id is None:
            node_id = self._next_node_id
        elif node_id in self._nodes:
            raise GraphError(f"Node id {node_id} already exists")
        # Ids are never reused, even after removals, so they stay unambiguous.
        self._next_node_id = max(self._next_node_id, node_id + 1)
        node = Node(node_id=node_id, name=name, op_type=op_type, attributes=dict(attributes or {}))
        self._nodes[node_id] = node
        self._name_index.setdefault(name, {})[node_id] = None
        return node

    def node(self, node_id: int) -> Node:
        try:
            return self._nodes[node_id]
        except KeyError:
            raise GraphError(f"Node {node_id} does not exist") from None

    def has_node(self, node_id: int) -> bool:
        return node_id in self._nodes

    @property
    def nodes(self) -> Iterator[Node]:
        return iter(self._nodes.values())

    def node_ids(self) -> list[int]:
        return list(self._nodes)

    def nodes_by_name(self, name: str) -> list[Node]:
        """All nodes with this exact name (names may be duplicated)."""
        return [self._nodes[i] for i in self._name_index.get(name, ())]

    def nodes_of_type(self, op_type: str) -> list[Node]:
        return [n for n in self._nodes.values() if n.op_type == op_type]

    def rename_node(self, node_id: int, new_name: str) -> None:
        node = self.node(node_id)
        self._unindex_name(node)
        node.name = new_name
        self._name_index.setdefault(new_name, {})[node_id] = None

    def remove_node(self, node_id: int) -> None:
        """Remove a node together with all edges attached to it."""
        node = self.node(node_id)
        for edge_id in list(node._in_edges) + list(node._out_edges):
            if edge_id in self._edges:
                self.remove_edge(edge_id)
        self._unindex_name(node)
        self._inputs.pop(node_id, None)
        self._outputs.pop(node_id, None)
        del self._nodes[node_id]

    def _unindex_name(self, node: Node) -> None:
        ids = self._name_index.get(node.name)
        if ids is not None:
            ids.pop(node.node_id, None)
            if not ids:
                del self._name_index[node.name]

    # ---------------------------------------------------------- model I/O nodes
    def mark_input(self, node_id: int) -> None:
        self.node(node_id)
        self._inputs[node_id] = None

    def mark_output(self, node_id: int) -> None:
        self.node(node_id)
        self._outputs[node_id] = None

    @property
    def inputs(self) -> list[int]:
        """Ids of model input nodes, in model order."""
        return list(self._inputs)

    @property
    def outputs(self) -> list[int]:
        """Ids of model output nodes, in model order."""
        return list(self._outputs)

    def is_input(self, node_id: int) -> bool:
        return node_id in self._inputs

    def is_output(self, node_id: int) -> bool:
        return node_id in self._outputs

    # ------------------------------------------------------------------ edges
    def add_edge(
        self,
        src: int,
        src_port: int,
        dst: int,
        dst_port: int,
        tensor: TensorInfo = UNKNOWN_TENSOR,
    ) -> Edge:
        """Connect ``src:src_port -> dst:dst_port``. Each input port accepts one edge."""
        if src_port < 0 or dst_port < 0:
            raise GraphError("Port indices must be non-negative")
        src_node = self.node(src)
        dst_node = self.node(dst)
        key = (dst, dst_port)
        if key in self._input_port_index:
            existing = self._edges[self._input_port_index[key]]
            raise GraphError(
                f"Input port {dst_port} of node {dst} ({dst_node.name!r}) is already connected "
                f"to node {existing.src} port {existing.src_port}"
            )
        edge = Edge(self._next_edge_id, src, src_port, dst, dst_port, tensor)
        self._next_edge_id += 1
        self._edges[edge.edge_id] = edge
        self._input_port_index[key] = edge.edge_id
        src_node._out_edges[edge.edge_id] = None
        dst_node._in_edges[edge.edge_id] = None
        return edge

    def edge(self, edge_id: int) -> Edge:
        try:
            return self._edges[edge_id]
        except KeyError:
            raise GraphError(f"Edge {edge_id} does not exist") from None

    def has_edge(self, edge_id: int) -> bool:
        return edge_id in self._edges

    @property
    def edges(self) -> Iterator[Edge]:
        return iter(self._edges.values())

    def remove_edge(self, edge_id: int) -> None:
        edge = self.edge(edge_id)
        del self._edges[edge_id]
        del self._input_port_index[(edge.dst, edge.dst_port)]
        self._nodes[edge.src]._out_edges.pop(edge_id, None)
        self._nodes[edge.dst]._in_edges.pop(edge_id, None)

    def in_edges(self, node_id: int) -> list[Edge]:
        """Incoming edges sorted by destination input port."""
        node = self.node(node_id)
        return sorted((self._edges[e] for e in node._in_edges), key=lambda e: e.dst_port)

    def out_edges(self, node_id: int) -> list[Edge]:
        """Outgoing edges sorted by source output port (stable for equal ports)."""
        node = self.node(node_id)
        return sorted((self._edges[e] for e in node._out_edges), key=lambda e: e.src_port)

    def in_degree(self, node_id: int) -> int:
        return len(self.node(node_id)._in_edges)

    def out_degree(self, node_id: int) -> int:
        return len(self.node(node_id)._out_edges)

    def input_edge(self, node_id: int, port: int) -> Edge | None:
        """The edge feeding input ``port`` of ``node_id``, if any."""
        edge_id = self._input_port_index.get((node_id, port))
        return None if edge_id is None else self._edges[edge_id]

    def predecessors(self, node_id: int) -> list[int]:
        """Distinct producer node ids, ordered by first input port."""
        return list(dict.fromkeys(e.src for e in self.in_edges(node_id)))

    def successors(self, node_id: int) -> list[int]:
        """Distinct consumer node ids, ordered by output port."""
        return list(dict.fromkeys(e.dst for e in self.out_edges(node_id)))

    def edges_between(self, src: int, dst: int) -> list[Edge]:
        return [e for e in self.out_edges(src) if e.dst == dst]

    # ---------------------------------------------------------------- utility
    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_edges(self) -> int:
        return len(self._edges)

    def copy(self) -> Graph:
        """Independent copy. Passes work in place; copy explicitly if the input must be kept.

        Edges and TensorInfo are immutable and therefore shared; nodes, their attributes
        and visual metadata are copied. Much faster than ``copy.deepcopy``.
        """
        clone = Graph(self.name)
        clone.metadata = dict(self.metadata)
        for node_id, node in self._nodes.items():
            visual = node.visual
            clone._nodes[node_id] = Node(
                node_id=node_id,
                name=node.name,
                op_type=node.op_type,
                attributes=dict(node.attributes),
                visual=VisualMetadata(
                    border_color=visual.border_color,
                    fill_color=visual.fill_color,
                    extra_rows=list(visual.extra_rows),
                    group=visual.group,
                    tags=dict(visual.tags),
                ),
                _in_edges=dict(node._in_edges),
                _out_edges=dict(node._out_edges),
            )
        clone._edges = dict(self._edges)
        clone._name_index = {name: dict(ids) for name, ids in self._name_index.items()}
        clone._input_port_index = dict(self._input_port_index)
        clone._inputs = dict(self._inputs)
        clone._outputs = dict(self._outputs)
        clone._next_node_id = self._next_node_id
        clone._next_edge_id = self._next_edge_id
        return clone

    def topological_order(self) -> list[int]:
        """Node ids in topological order (Kahn's algorithm, O(V + E)).

        Raises GraphError if the graph contains a cycle.
        """
        in_degree = {nid: len(n._in_edges) for nid, n in self._nodes.items()}
        ready = [nid for nid, d in in_degree.items() if d == 0]
        order: list[int] = []
        while ready:
            nid = ready.pop()
            order.append(nid)
            for edge_id in self._nodes[nid]._out_edges:
                dst = self._edges[edge_id].dst
                in_degree[dst] -= 1
                if in_degree[dst] == 0:
                    ready.append(dst)
        if len(order) != len(self._nodes):
            raise GraphError("Graph contains a cycle")
        return order

    def validate(self) -> None:
        """Check internal consistency; raises GraphError describing the first problem."""
        seen_ports: set[tuple[int, int]] = set()
        for edge_id, edge in self._edges.items():
            if edge.src not in self._nodes or edge.dst not in self._nodes:
                raise GraphError(f"Edge {edge_id} references a missing node")
            if edge_id not in self._nodes[edge.src]._out_edges:
                raise GraphError(f"Edge {edge_id} missing from out-edges of node {edge.src}")
            if edge_id not in self._nodes[edge.dst]._in_edges:
                raise GraphError(f"Edge {edge_id} missing from in-edges of node {edge.dst}")
            key = (edge.dst, edge.dst_port)
            if key in seen_ports:
                raise GraphError(f"Input port {edge.dst_port} of node {edge.dst} has several edges")
            seen_ports.add(key)
            if self._input_port_index.get(key) != edge_id:
                raise GraphError(f"Input port index is stale for edge {edge_id}")
        if len(self._input_port_index) != len(self._edges):
            raise GraphError("Input port index references removed edges")
        for node_id, node in self._nodes.items():
            for edge_id in itertools.chain(node._in_edges, node._out_edges):
                if edge_id not in self._edges:
                    raise GraphError(f"Node {node_id} references removed edge {edge_id}")
            if node_id not in self._name_index.get(node.name, {}):
                raise GraphError(f"Name index is stale for node {node_id}")
        for node_id in itertools.chain(self._inputs, self._outputs):
            if node_id not in self._nodes:
                raise GraphError(f"Model input/output {node_id} does not exist")

    def collapse(
        self,
        node_ids: Iterable[int],
        name: str,
        op_type: str,
        attributes: dict[str, str] | None = None,
    ) -> Node:
        """Replace a set of nodes by one node, keeping every external connection.

        Ports of the new node correspond to distinct tensors: every external tensor
        ``(producer, output port)`` read by the set becomes one input port (numbered in
        order of first use: inner node position in ``node_ids``, then inner input port),
        and every inner tensor read outside becomes one output port. Tensor metadata is
        preserved.
        """
        members = list(dict.fromkeys(node_ids))
        if not members:
            raise GraphError("Cannot collapse an empty set of nodes")
        member_set = set(members)
        for nid in members:
            self.node(nid)

        incoming: list[Edge] = []
        outgoing: list[Edge] = []
        for nid in members:
            incoming.extend(e for e in self.in_edges(nid) if e.src not in member_set)
            outgoing.extend(e for e in self.out_edges(nid) if e.dst not in member_set)

        is_input = any(self.is_input(n) for n in members)
        is_output = any(self.is_output(n) for n in members)
        for nid in members:
            self.remove_node(nid)

        new_node = self.add_node(name, op_type, attributes)
        if is_input:
            self.mark_input(new_node.node_id)
        if is_output:
            self.mark_output(new_node.node_id)
        input_ports: dict[tuple[int, int], int] = {}
        for edge in incoming:
            key = (edge.src, edge.src_port)
            if key not in input_ports:
                input_ports[key] = len(input_ports)
                self.add_edge(edge.src, edge.src_port, new_node.node_id, input_ports[key], edge.tensor)
        output_ports: dict[tuple[int, int], int] = {}
        for edge in outgoing:
            port = output_ports.setdefault((edge.src, edge.src_port), len(output_ports))
            self.add_edge(new_node.node_id, port, edge.dst, edge.dst_port, edge.tensor)
        return new_node

    def __repr__(self) -> str:
        return f"Graph(name={self.name!r}, nodes={self.num_nodes}, edges={self.num_edges})"
