"""Highlighting and Constant hiding passes, tested on synthetic graphs (no parser/renderer)."""

from __future__ import annotations

import pytest

from mgv.graph import Graph
from mgv.graph import TensorInfo
from mgv.passes import HideConstantsPass
from mgv.passes import HighlightNodesPass
from mgv.passes import PassConfigError


def _node(graph: Graph, name: str):
    return graph.nodes_by_name(name)[0]


# ------------------------------------------------------------------- highlight
def test_highlight_only_matching_nodes(shared_graph: Graph):
    before = {
        n.node_id: (n.visual.border_color, n.visual.fill_color, list(n.visual.extra_rows)) for n in shared_graph.nodes
    }
    edges_before = shared_graph.num_edges
    pass_ = HighlightNodesPass(names=["mm0", "add"])
    pass_.apply(shared_graph)
    highlighted = {n.name for n in shared_graph.nodes if n.visual.border_color == "red"}
    assert highlighted == {"mm0", "add"}
    for node in shared_graph.nodes:
        if node.name not in highlighted:
            assert (node.visual.border_color, node.visual.fill_color, node.visual.extra_rows) == before[node.node_id]
    assert shared_graph.num_edges == edges_before
    assert pass_.unmatched == []


def test_highlight_duplicate_names_and_unmatched():
    g = Graph()
    a = g.add_node("dup", "Add")
    b = g.add_node("dup", "Multiply")
    c = g.add_node("other", "Relu")
    pass_ = HighlightNodesPass(names=["dup", "nope"], color="#00FF00")
    pass_.apply(g)
    assert a.visual.border_color == b.visual.border_color == "#00FF00"
    assert c.visual.border_color is None
    assert pass_.unmatched == ["nope"]


def test_highlight_regex(shared_graph: Graph):
    pass_ = HighlightNodesPass(names=[r"mm\d", "zzz.*"], regex=True)
    pass_.apply(shared_graph)
    assert {n.name for n in shared_graph.nodes if n.visual.border_color} == {"mm0", "mm1"}
    assert pass_.unmatched == ["zzz.*"]


def test_highlight_rejects_bad_options():
    with pytest.raises(PassConfigError):
        HighlightNodesPass(names=["("], regex=True)
    with pytest.raises(PassConfigError):
        HighlightNodesPass(color="")
    with pytest.raises(PassConfigError):
        HighlightNodesPass(unknown_option=1)


# -------------------------------------------------------------- hide constants
def test_hide_single_consumer_constant(matmul_graph: Graph):
    HideConstantsPass().apply(matmul_graph)
    matmul_graph.validate()
    assert matmul_graph.nodes_of_type("Constant") == []
    mm = _node(matmul_graph, "matmul")
    assert mm.visual.extra_rows == ["[1]: fp32[1024, 768]"]
    # The data input keeps its original port.
    assert [(e.src, e.dst_port) for e in matmul_graph.in_edges(mm.node_id)] == [(0, 0)]
    assert matmul_graph.num_edges == 2


def test_hide_shared_constant_marks_every_consumer(shared_graph: Graph):
    w_id = _node(shared_graph, "w").node_id
    HideConstantsPass().apply(shared_graph)
    shared_graph.validate()
    assert _node(shared_graph, "mm0").visual.extra_rows == [f"[1]: fp32[4, 4] (shared: {w_id})"]
    assert _node(shared_graph, "mm1").visual.extra_rows == [f"[1]: fp32[4, 4] (shared: {w_id})"]
    # Single-consumer constants have no marker; scalar shapes are kept.
    assert _node(shared_graph, "add").visual.extra_rows == ["[2]: fp32[4]"]
    assert _node(shared_graph, "split").visual.extra_rows == ["[1]: i64[]"]
    assert shared_graph.nodes_of_type("Constant") == []


def test_hide_preserves_unrelated_connections(shared_graph: Graph):
    def non_constant_edges(g: Graph):
        return sorted(
            (g.node(e.src).name, e.src_port, g.node(e.dst).name, e.dst_port, str(e.tensor))
            for e in g.edges
            if g.node(e.src).op_type != "Constant"
        )

    expected = non_constant_edges(shared_graph)
    HideConstantsPass().apply(shared_graph)
    assert non_constant_edges(shared_graph) == expected


def test_hide_rows_sorted_by_port_and_appended_to_existing_rows():
    g = Graph()
    x = g.add_node("x", "Parameter").node_id
    c2 = g.add_node("c2", "Constant").node_id
    c1 = g.add_node("c1", "Constant").node_id
    op = g.add_node("op", "Custom")
    op.visual.extra_rows.append("note")
    g.add_edge(c2, 0, op.node_id, 2, TensorInfo("f16", (3,)))
    g.add_edge(x, 0, op.node_id, 0)
    g.add_edge(c1, 0, op.node_id, 1, TensorInfo("i32", (1,)))
    HideConstantsPass().apply(g)
    assert op.visual.extra_rows == ["note", "[1]: i32[1]", "[2]: fp16[3]"]


def test_same_constant_on_two_ports_of_one_node_is_shared():
    g = Graph()
    c = g.add_node("c", "Constant").node_id
    mul = g.add_node("mul", "Multiply")
    g.add_edge(c, 0, mul.node_id, 0, TensorInfo("f32", (2,)))
    g.add_edge(c, 0, mul.node_id, 1, TensorInfo("f32", (2,)))
    HideConstantsPass().apply(g)
    assert mul.visual.extra_rows == [f"[0]: fp32[2] (shared: {c})", f"[1]: fp32[2] (shared: {c})"]


def test_constant_kept_while_a_visible_connection_remains():
    g = Graph()
    c = g.add_node("shape", "Constant").node_id
    x = g.add_node("x", "Parameter").node_id
    reshape = g.add_node("reshape", "Reshape").node_id
    add = g.add_node("add", "Add")
    g.add_edge(x, 0, reshape, 0)
    g.add_edge(c, 0, reshape, 1, TensorInfo("i64", (2,)))
    g.add_edge(c, 0, add.node_id, 1, TensorInfo("i64", (2,)))
    g.add_edge(reshape, 0, add.node_id, 0)

    HideConstantsPass(keep_for=["Reshape"]).apply(g)
    g.validate()
    assert g.has_node(c)
    assert [g.edge(e).dst for e in g.node(c)._out_edges] == [reshape]
    assert add.visual.extra_rows == [f"[1]: i64[2] (shared: {c})"]


def test_unused_constant_left_untouched_and_custom_constant_types():
    g = Graph()
    unused = g.add_node("unused", "Constant").node_id
    init = g.add_node("init", "Initializer").node_id
    op = g.add_node("op", "Relu")
    g.add_edge(init, 0, op.node_id, 0, TensorInfo(None, None))
    HideConstantsPass(constant_types=["Initializer"]).apply(g)
    assert g.has_node(unused)
    assert not g.has_node(init)
    assert op.visual.extra_rows == ["[0]: ?[...]"]


def test_hide_constants_is_idempotent(shared_graph: Graph):
    HideConstantsPass().apply(shared_graph)
    rows = {n.node_id: list(n.visual.extra_rows) for n in shared_graph.nodes}
    HideConstantsPass().apply(shared_graph)
    assert {n.node_id: n.visual.extra_rows for n in shared_graph.nodes} == rows
