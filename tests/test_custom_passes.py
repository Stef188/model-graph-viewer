"""Custom passes (fold-constant-subgraphs, group/collapse-scopes, detach-high-fanout) on synthetic graphs."""

from __future__ import annotations

import re

import pytest

from mgv.graph import Graph
from mgv.graph import TensorInfo
from mgv.passes import CollapseScopesPass
from mgv.passes import DetachHighFanoutPass
from mgv.passes import FoldConstantSubgraphsPass
from mgv.passes import GroupScopesPass
from mgv.passes import HideConstantsPass
from mgv.passes import HighlightNodesPass
from mgv.passes import PassConfigError
from mgv.passes import Pipeline
from mgv.passes.scopes import assign_scopes


def _id(graph: Graph, name: str) -> int:
    return graph.nodes_by_name(name)[0].node_id


# ------------------------------------------------------- fold constant subgraphs
def make_decompression_graph() -> Graph:
    """fp16 weight (Convert) feeding one MatMul and an int8 weight (Convert/Subtract/Multiply) shared by two."""
    g = Graph()
    x = g.add_node("x", "Parameter").node_id
    g.mark_input(x)
    w16 = g.add_node("w16", "Constant").node_id
    cvt16 = g.add_node("w16/convert", "Convert").node_id
    mm0 = g.add_node("mm0", "MatMul").node_id
    g.add_edge(w16, 0, cvt16, 0, TensorInfo("f16", (8, 8)))
    g.add_edge(x, 0, mm0, 0, TensorInfo("f32", ("?", 8)))
    g.add_edge(cvt16, 0, mm0, 1, TensorInfo("f32", (8, 8)))

    w8 = g.add_node("w8", "Constant").node_id
    zp = g.add_node("zp", "Constant").node_id
    scale = g.add_node("scale", "Constant").node_id
    cvt8 = g.add_node("w8/convert", "Convert").node_id
    cvt_zp = g.add_node("zp/convert", "Convert").node_id
    sub = g.add_node("w8/sub", "Subtract").node_id
    mul = g.add_node("w8/mul", "Multiply").node_id
    g.add_edge(w8, 0, cvt8, 0, TensorInfo("u8", (8, 8)))
    g.add_edge(zp, 0, cvt_zp, 0, TensorInfo("u8", (8, 1)))
    g.add_edge(cvt8, 0, sub, 0, TensorInfo("f32", (8, 8)))
    g.add_edge(cvt_zp, 0, sub, 1, TensorInfo("f32", (8, 1)))
    g.add_edge(sub, 0, mul, 0, TensorInfo("f32", (8, 8)))
    g.add_edge(scale, 0, mul, 1, TensorInfo("f32", (8, 1)))
    mm1 = g.add_node("mm1", "MatMul").node_id
    mm2 = g.add_node("mm2", "MatMul").node_id
    g.add_edge(mm0, 0, mm1, 0, TensorInfo("f32", ("?", 8)))
    g.add_edge(mul, 0, mm1, 1, TensorInfo("f32", (8, 8)))
    g.add_edge(mm1, 0, mm2, 0, TensorInfo("f32", ("?", 8)))
    g.add_edge(mul, 0, mm2, 1, TensorInfo("f32", (8, 8)))
    out = g.add_node("out", "Result").node_id
    g.mark_output(out)
    g.add_edge(mm2, 0, out, 0, TensorInfo("f32", ("?", 8)))
    # A Multiply with a non-constant input must not be folded.
    return g


def test_fold_decompression_chains():
    g = make_decompression_graph()
    mul_id = _id(g, "w8/mul")
    FoldConstantSubgraphsPass().apply(g)
    g.validate()
    assert g.node(_id(g, "mm0")).visual.extra_rows == ["[1]: fp16→fp32[8, 8]"]
    expected = f"[1]: u8→fp32[8, 8] (Convert→Subtract→Multiply) (shared: {mul_id})"
    assert g.node(_id(g, "mm1")).visual.extra_rows == [expected]
    assert g.node(_id(g, "mm2")).visual.extra_rows == [expected]
    assert sorted(n.op_type for n in g.nodes) == ["MatMul", "MatMul", "MatMul", "Parameter", "Result"]
    # Data path untouched.
    assert [(g.node(e.src).name, e.dst_port) for e in g.in_edges(_id(g, "mm2"))] == [("mm1", 0)]


def test_fold_keeps_ops_with_non_constant_inputs_and_plain_constants():
    g = Graph()
    x = g.add_node("x", "Parameter").node_id
    c = g.add_node("c", "Constant").node_id
    mul = g.add_node("mul", "Multiply").node_id
    g.add_edge(x, 0, mul, 0)
    g.add_edge(c, 0, mul, 1, TensorInfo("f32", (1,)))
    FoldConstantSubgraphsPass().apply(g)
    assert g.num_nodes == 3 and g.num_edges == 2  # plain constants are left to hide-constants
    FoldConstantSubgraphsPass(include_plain_constants=True).apply(g)
    assert not g.has_node(c)
    assert g.node(mul).visual.extra_rows == ["[1]: fp32[1]"]


def test_fold_keeps_shared_source_still_used_directly():
    g = Graph()
    c = g.add_node("c", "Constant").node_id
    cvt = g.add_node("cvt", "Convert").node_id
    a = g.add_node("a", "Add").node_id
    b = g.add_node("b", "Add").node_id
    g.add_edge(c, 0, cvt, 0, TensorInfo("f16", (2,)))
    g.add_edge(cvt, 0, a, 0, TensorInfo("f32", (2,)))
    g.add_edge(c, 0, b, 0, TensorInfo("f16", (2,)))
    FoldConstantSubgraphsPass().apply(g)
    g.validate()
    assert not g.has_node(cvt)
    assert g.has_node(c) and [e.dst for e in g.out_edges(c)] == [b]
    HideConstantsPass().apply(g)
    assert g.node(b).visual.extra_rows == ["[0]: fp16[2]"]


def test_fold_then_hide_pipeline_on_decompression_graph():
    g = make_decompression_graph()
    Pipeline([FoldConstantSubgraphsPass(), HideConstantsPass()]).run(g, validate=True)
    assert not g.nodes_of_type("Constant") and not g.nodes_of_type("Convert")


# ------------------------------------------------------------------- scopes
def make_layered_graph(num_layers: int = 3) -> Graph:
    """x -> [layer i: a -> b, with a helper node 'Gather_<i>' feeding b] -> out, plus a shared mask."""
    g = Graph()
    x = g.add_node("x", "Parameter").node_id
    g.mark_input(x)
    mask = g.add_node("mask", "Parameter").node_id
    g.mark_input(mask)
    prev = x
    for i in range(num_layers):
        a = g.add_node(f"model.layers.{i}.attn/MatMul", "MatMul").node_id
        helper = g.add_node(f"Gather_{100 + i}", "Gather").node_id
        b = g.add_node(f"model.layers.{i}.mlp/Add", "Add").node_id
        g.add_edge(prev, 0, a, 0, TensorInfo("f32", (1, 4)))
        g.add_edge(mask, 0, a, 1, TensorInfo("boolean", (1, 1)))
        g.add_edge(a, 0, b, 0, TensorInfo("f32", (1, 4)))
        g.add_edge(mask, 0, helper, 0, TensorInfo("boolean", (1, 1)))
        g.add_edge(helper, 0, b, 1, TensorInfo("f32", (1, 4)))
        prev = b
    out = g.add_node("out", "Result").node_id
    g.mark_output(out)
    g.add_edge(prev, 0, out, 0, TensorInfo("f32", (1, 4)))
    return g


def test_assign_scopes_with_absorption():
    g = make_layered_graph()
    pattern = re.compile(r"layers\.\d+")
    plain = assign_scopes(g, pattern)
    assert _id(g, "Gather_100") not in plain
    absorbed = assign_scopes(g, pattern, re.compile(r"[A-Za-z]+_\d+"))
    assert absorbed[_id(g, "Gather_101")] == "layers.1"
    assert _id(g, "mask") not in absorbed  # model inputs are never absorbed


def test_group_scopes_sets_visual_groups_only():
    g = make_layered_graph()
    edges_before = g.num_edges
    GroupScopesPass().apply(g)
    groups = {n.name: n.visual.group for n in g.nodes}
    assert groups["model.layers.2.mlp/Add"] == "layers.2"
    assert groups["Gather_102"] == "layers.2"
    assert groups["x"] is None
    assert g.num_edges == edges_before


def test_group_scopes_pattern_with_group_and_no_absorb():
    g = make_layered_graph()
    GroupScopesPass(pattern=r"layers\.\d+\.(\w+)", absorb=False).apply(g)
    assert g.node(_id(g, "model.layers.0.attn/MatMul")).visual.group == "attn"
    assert g.node(_id(g, "Gather_100")).visual.group is None


def test_collapse_scopes_keeps_external_connections():
    g = make_layered_graph()
    HighlightNodesPass(names=["model.layers.1.mlp/Add"]).apply(g)
    pass_ = CollapseScopesPass()
    pass_.apply(g)
    g.validate()
    g.topological_order()  # still acyclic
    assert pass_.skipped == []
    layers = [n for n in g.nodes if n.name.startswith("layers.")]
    assert [n.name for n in layers] == ["layers.0", "layers.1", "layers.2"]
    l0, l1, l2 = layers
    assert l0.attributes["ops"].startswith("3 (")
    # The chain x -> layers.0 -> layers.1 -> layers.2 -> out is preserved.
    assert g.predecessors(l1.node_id) == [l0.node_id, _id(g, "mask")]
    assert g.successors(l2.node_id) == [_id(g, "out")]
    # mask is one tensor -> one input port per layer, although two inner nodes read it.
    assert len([e for e in g.in_edges(l1.node_id) if e.src == _id(g, "mask")]) == 1
    assert l1.visual.border_color == "red" and l0.visual.border_color is None


def test_collapse_scopes_absorbs_paths_that_leave_and_reenter():
    """layers.0: a -> (outside helper 'Relu') -> b; collapsing must take the helper too."""
    g = Graph()
    a = g.add_node("layers.0/a", "MatMul").node_id
    outside = g.add_node("relu", "Relu").node_id
    b = g.add_node("layers.0/b", "Add").node_id
    g.add_edge(a, 0, outside, 0)
    g.add_edge(outside, 0, b, 0)
    g.add_edge(a, 0, b, 1)
    CollapseScopesPass(absorb=False).apply(g)
    g.validate()
    assert [n.name for n in g.nodes] == ["layers.0"]


def test_collapse_scopes_skips_when_hull_contains_other_scope():
    g = Graph()
    a = g.add_node("layers.0/a", "MatMul").node_id
    other = g.add_node("layers.1/x", "Relu").node_id
    b = g.add_node("layers.0/b", "Add").node_id
    c = g.add_node("layers.1/y", "Relu").node_id
    g.add_edge(a, 0, other, 0)
    g.add_edge(other, 0, b, 0)
    g.add_edge(b, 0, c, 0)
    pass_ = CollapseScopesPass(absorb=False)
    pass_.apply(g)
    g.validate()
    g.topological_order()
    assert "layers.0" in pass_.skipped


def test_collapse_min_nodes_and_option_validation():
    g = make_layered_graph(1)
    CollapseScopesPass(min_nodes=10).apply(g)
    assert g.nodes_by_name("layers.0") == []
    with pytest.raises(PassConfigError):
        CollapseScopesPass(min_nodes=0)
    with pytest.raises(PassConfigError):
        GroupScopesPass(pattern="(")


# ------------------------------------------------------------- detach fan-out
def test_detach_high_fanout():
    g = make_layered_graph(3)
    mask = _id(g, "mask")
    DetachHighFanoutPass(min_consumers=4).apply(g)
    g.validate()
    assert g.out_degree(mask) == 0
    assert g.node(mask).visual.extra_rows == ["out 0 → 6 consumers (detached)"]
    attn0 = g.node(_id(g, "model.layers.0.attn/MatMul"))
    assert attn0.visual.extra_rows == [f"[1]: boolean[1, 1] ← Parameter #{mask}:0"]
    # Tensors with few consumers keep their edges.
    assert g.in_degree(attn0.node_id) == 1


def test_detach_respects_threshold_and_producer_types():
    g = make_layered_graph(3)
    edges = g.num_edges
    DetachHighFanoutPass(min_consumers=7).apply(g)
    assert g.num_edges == edges
    DetachHighFanoutPass(min_consumers=2, producer_types=["Gather"]).apply(g)
    assert g.num_edges == edges
    with pytest.raises(PassConfigError):
        DetachHighFanoutPass(min_consumers=1)


def test_full_overview_pipeline_keeps_graph_valid():
    g = make_decompression_graph()
    pipeline = Pipeline.from_config(
        [
            {"pass": "fold-constant-subgraphs"},
            {"pass": "hide-constants"},
            {"pass": "collapse-scopes", "options": {"pattern": "mm\\d"}},
            {"pass": "detach-high-fanout", "options": {"min_consumers": 2}},
            {"pass": "highlight", "options": {"names": ["mm1"]}},
        ]
    )
    pipeline.run(g, validate=True)
    assert [r.name for r in pipeline.reports][-1] == "highlight"


# ---------------------------------------------------------------- select nodes
def test_select_nodes_with_context():
    from mgv.passes import SelectNodesPass

    g = make_layered_graph(3)
    SelectNodesPass(pattern=r"layers\.1\.", context=1).apply(g)
    g.validate()
    names = {n.name for n in g.nodes}
    assert {"model.layers.1.attn/MatMul", "model.layers.1.mlp/Add"} <= names
    # one hop: previous layer output, the mask, the helper and the next layer input
    assert {"model.layers.0.mlp/Add", "mask", "Gather_101", "model.layers.2.attn/MatMul"} <= names
    assert "x" not in names and "out" not in names
    assert g.nodes_by_name("mask")[0].visual.fill_color is not None
    assert g.nodes_by_name("model.layers.1.mlp/Add")[0].visual.fill_color is None


def test_select_nodes_without_context_and_validation():
    from mgv.passes import SelectNodesPass

    g = make_layered_graph(2)
    SelectNodesPass(pattern="mask", context=0).apply(g)
    assert [n.name for n in g.nodes] == ["mask"] and g.num_edges == 0
    with pytest.raises(PassConfigError):
        SelectNodesPass()
    with pytest.raises(PassConfigError):
        SelectNodesPass(pattern="x", context=-1)


def test_collapse_scopes_never_creates_cycle_between_two_scopes():
    """A = {a1, a2}, B = {b1, b2}; a1 -> b1 and b2 -> a2. Each set is convex on its own,
    but collapsing both would give A -> B -> A, so both stay expanded."""
    g = Graph()
    a1 = g.add_node("A/a1", "Relu").node_id
    a2 = g.add_node("A/a2", "Relu").node_id
    b1 = g.add_node("B/b1", "Relu").node_id
    b2 = g.add_node("B/b2", "Relu").node_id
    g.add_edge(a1, 0, b1, 0)
    g.add_edge(b2, 0, a2, 0)
    pass_ = CollapseScopesPass(pattern=r"^(A|B)/", absorb=False)
    pass_.apply(g)
    g.validate()
    g.topological_order()
    assert sorted(pass_.skipped) == ["A", "B"]
    assert g.num_nodes == 4


def test_strongly_connected_components():
    from mgv.passes.scopes import strongly_connected_components

    adjacency = {1: {2}, 2: {3}, 3: {1, 4}, 4: {5}, 5: {4}, 6: set()}
    components = sorted(sorted(c) for c in strongly_connected_components(adjacency))
    assert components == [[1, 2, 3], [4, 5], [6]]
    # Deep chains do not hit the recursion limit.
    chain = {i: {i + 1} for i in range(20000)}
    chain[20000] = set()
    assert len(strongly_connected_components(chain)) == 20001
