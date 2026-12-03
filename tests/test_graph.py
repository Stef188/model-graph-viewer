from __future__ import annotations

import pytest

from mgv.graph import Graph
from mgv.graph import GraphError
from mgv.graph import TensorInfo
from mgv.graph import display_dtype


def test_nodes_get_unique_ids_independent_of_names():
    g = Graph()
    a = g.add_node("same", "Add")
    b = g.add_node("same", "Add")
    assert a.node_id != b.node_id
    assert [n.node_id for n in g.nodes_by_name("same")] == [a.node_id, b.node_id]
    assert g.nodes_by_name("missing") == []


def test_explicit_node_id_and_conflict():
    g = Graph()
    g.add_node("a", "Relu", node_id=10)
    assert g.add_node("b", "Relu").node_id == 11
    with pytest.raises(GraphError):
        g.add_node("c", "Relu", node_id=10)


def test_ids_are_not_reused_after_removal():
    g = Graph()
    a = g.add_node("a", "Relu")
    g.remove_node(a.node_id)
    assert g.add_node("b", "Relu").node_id != a.node_id


def test_edges_keep_port_indices(matmul_graph: Graph):
    mm = matmul_graph.nodes_by_name("matmul")[0]
    in_edges = matmul_graph.in_edges(mm.node_id)
    assert [(e.src, e.src_port, e.dst_port) for e in in_edges] == [(0, 0, 0), (1, 0, 1)]
    assert matmul_graph.input_edge(mm.node_id, 1).tensor == TensorInfo("f32", (1024, 768))
    assert matmul_graph.input_edge(mm.node_id, 2) is None
    assert matmul_graph.predecessors(mm.node_id) == [0, 1]
    assert matmul_graph.successors(mm.node_id) == [3]


def test_multiple_outputs_and_inputs_preserve_port_mapping():
    """The Split/MatMul/Add example of the assignment."""
    g = Graph()
    split = g.add_node("split", "Split").node_id
    const = g.add_node("c", "Constant").node_id
    mm = g.add_node("mm", "MatMul").node_id
    add = g.add_node("add", "Add").node_id
    g.add_edge(split, 0, mm, 0)
    g.add_edge(const, 0, mm, 1)
    g.add_edge(split, 1, add, 0)
    g.add_edge(mm, 0, add, 1)
    add_inputs = {e.dst_port: (e.src, e.src_port) for e in g.in_edges(add)}
    assert add_inputs == {0: (split, 1), 1: (mm, 0)}
    assert [(e.src_port, e.dst, e.dst_port) for e in g.out_edges(split)] == [(0, mm, 0), (1, add, 0)]


def test_multiple_edges_between_same_nodes():
    g = Graph()
    a = g.add_node("a", "Relu").node_id
    mul = g.add_node("mul", "Multiply").node_id
    g.add_edge(a, 0, mul, 0)
    g.add_edge(a, 0, mul, 1)
    assert len(g.edges_between(a, mul)) == 2
    assert g.successors(a) == [mul]  # distinct nodes
    assert g.out_degree(a) == 2 and g.in_degree(mul) == 2
    g.remove_edge(g.edges_between(a, mul)[0].edge_id)
    assert [e.dst_port for e in g.edges_between(a, mul)] == [1]


def test_input_port_accepts_one_edge():
    g = Graph()
    a = g.add_node("a", "Relu").node_id
    b = g.add_node("b", "Relu").node_id
    g.add_edge(a, 0, b, 0)
    with pytest.raises(GraphError, match="already connected"):
        g.add_edge(a, 0, b, 0)


def test_invalid_edges_are_rejected():
    g = Graph()
    a = g.add_node("a", "Relu").node_id
    with pytest.raises(GraphError):
        g.add_edge(a, 0, 99, 0)
    with pytest.raises(GraphError):
        g.add_edge(a, -1, a, 0)


def test_remove_node_removes_incident_edges_and_io_marks(matmul_graph: Graph):
    mm = matmul_graph.nodes_by_name("matmul")[0].node_id
    matmul_graph.remove_node(mm)
    assert matmul_graph.num_edges == 0
    assert matmul_graph.num_nodes == 3
    assert matmul_graph.out_degree(0) == 0
    matmul_graph.remove_node(0)
    assert matmul_graph.inputs == []
    matmul_graph.validate()


def test_inputs_and_outputs(matmul_graph: Graph):
    assert matmul_graph.inputs == [0]
    assert matmul_graph.outputs == [3]
    assert matmul_graph.is_input(0) and matmul_graph.is_output(3)


def test_dynamic_and_missing_tensor_metadata():
    assert str(TensorInfo("f32", ("?", 4))) == "fp32[?, 4]"
    assert str(TensorInfo("f16", (ov_range := "1..512", 2048))) == f"fp16[{ov_range}, 2048]"
    assert str(TensorInfo("i64", ())) == "i64[]"
    assert str(TensorInfo("f32", None)) == "fp32[...]"
    assert str(TensorInfo()) == "?[...]"
    assert TensorInfo("f32", (1, 2)).is_static
    assert not TensorInfo("f32", ("?", 2)).is_static
    assert not TensorInfo("f32", None).is_static
    assert display_dtype("bf16") == "bf16"

    g = Graph()
    a = g.add_node("a", "Relu").node_id
    b = g.add_node("b", "Relu").node_id
    edge = g.add_edge(a, 0, b, 0)  # no metadata at all
    assert edge.tensor.dtype is None and edge.tensor.shape is None


def test_rename_updates_name_index():
    g = Graph()
    a = g.add_node("old", "Relu").node_id
    g.rename_node(a, "new")
    assert g.nodes_by_name("old") == []
    assert g.nodes_by_name("new")[0].node_id == a
    g.validate()


def test_copy_is_independent(shared_graph: Graph):
    clone = shared_graph.copy()
    clone.remove_node(0)
    clone.node(1).visual.border_color = "red"
    assert shared_graph.has_node(0)
    assert shared_graph.node(1).visual.border_color is None
    shared_graph.validate()
    clone.validate()


def test_topological_order_and_cycle_detection(shared_graph: Graph):
    order = shared_graph.topological_order()
    position = {nid: i for i, nid in enumerate(order)}
    assert all(position[e.src] < position[e.dst] for e in shared_graph.edges)

    g = Graph()
    a = g.add_node("a", "Relu").node_id
    b = g.add_node("b", "Relu").node_id
    g.add_edge(a, 0, b, 0)
    g.add_edge(b, 0, a, 0)
    with pytest.raises(GraphError, match="cycle"):
        g.topological_order()


def test_validate_detects_corruption(matmul_graph: Graph):
    matmul_graph.validate()
    edge = next(iter(matmul_graph.edges))
    matmul_graph.node(edge.dst)._in_edges.pop(edge.edge_id)
    with pytest.raises(GraphError):
        matmul_graph.validate()


def test_collapse_reroutes_external_connections(shared_graph: Graph):
    mm0 = shared_graph.nodes_by_name("mm0")[0].node_id
    mm1 = shared_graph.nodes_by_name("mm1")[0].node_id
    add = shared_graph.nodes_by_name("add")[0].node_id
    split = shared_graph.nodes_by_name("split")[0].node_id
    out = shared_graph.nodes_by_name("out")[0].node_id

    group = shared_graph.collapse([mm0, mm1, add], "block", "Block")
    shared_graph.validate()
    inputs = [(e.src, e.src_port, e.dst_port, str(e.tensor)) for e in shared_graph.in_edges(group.node_id)]
    w = shared_graph.nodes_by_name("w")[0].node_id
    bias = shared_graph.nodes_by_name("bias")[0].node_id
    assert inputs == [
        (split, 0, 0, "fp32[?, 4]"),
        (w, 0, 1, "fp32[4, 4]"),
        (split, 1, 2, "fp32[?, 4]"),
        (bias, 0, 3, "fp32[4]"),  # w is read twice inside but is one tensor -> one port
    ]
    assert [(e.src_port, e.dst) for e in shared_graph.out_edges(group.node_id)] == [(0, out)]
    for nid in (mm0, mm1, add):
        assert not shared_graph.has_node(nid)


def test_collapse_keeps_io_marks_and_shares_output_ports():
    g = Graph()
    x = g.add_node("x", "Parameter").node_id
    relu = g.add_node("relu", "Relu").node_id
    a = g.add_node("a", "Abs").node_id
    b = g.add_node("b", "Abs").node_id
    g.mark_input(x)
    g.add_edge(x, 0, relu, 0)
    g.add_edge(relu, 0, a, 0)
    g.add_edge(relu, 0, b, 0)
    group = g.collapse([x, relu], "stem", "Stem")
    assert g.is_input(group.node_id)
    # Both consumers read the same inner tensor -> same output port.
    assert [e.src_port for e in g.out_edges(group.node_id)] == [0, 0]
    with pytest.raises(GraphError):
        g.collapse([], "empty", "Empty")
