from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from conftest import requires_dot

from mgv.graph import Graph
from mgv.graph import TensorInfo
from mgv.passes import GroupScopesPass
from mgv.passes import HideConstantsPass
from mgv.passes import HighlightNodesPass
from mgv.render import GraphvizRenderer
from mgv.render import RenderError
from mgv.render import color_for_type

SVG_NS = "{http://www.w3.org/2000/svg}"


def _svg_groups(path: Path) -> dict[str, ET.Element]:
    root = ET.parse(path).getroot()  # raises if the SVG is not well-formed XML
    assert root.tag == f"{SVG_NS}svg"
    return {g.get("id"): g for g in root.iter(f"{SVG_NS}g") if g.get("id")}


def _node_shape_stroke(group: ET.Element) -> str | None:
    for child in group.iter():
        if child.tag in (f"{SVG_NS}path", f"{SVG_NS}polygon") and child.get("stroke") not in (None, "transparent"):
            return child.get("stroke")
    return None


def _text(group: ET.Element) -> str:
    return " ".join(t.text or "" for t in group.iter(f"{SVG_NS}text"))


# ------------------------------------------------------------ DOT generation
def test_dot_contains_nodes_edges_ports_and_labels(shared_graph: Graph):
    dot = GraphvizRenderer().to_dot(shared_graph)
    assert dot.startswith('digraph "shared" {')
    assert 'rankdir="TB"' in dot
    for node in shared_graph.nodes:
        assert f'id="node{node.node_id}"' in dot
    # Split has two outputs -> port cells and port-anchored edges.
    split = shared_graph.nodes_by_name("split")[0].node_id
    add = shared_graph.nodes_by_name("add")[0].node_id
    assert 'PORT="o1"' in dot and f"n{split}:o1:s ->" in dot
    assert f"-> n{add}:i2:n" in dot
    assert 'label=" fp32[?, 4]"' in dot


def test_auto_ports_hidden_for_single_port_zero(matmul_graph: Graph):
    HideConstantsPass().apply(matmul_graph)
    dot = GraphvizRenderer().to_dot(matmul_graph)
    assert "PORT=" not in dot
    assert "[1]: fp32[1024, 768]" in dot
    assert "PORT=" in GraphvizRenderer(ports="always").to_dot(matmul_graph)


def test_highlight_and_unknown_types_in_dot():
    g = Graph()
    a = g.add_node("a", "MyBrandNewOp")
    b = g.add_node('b <&> "quoted"', "Relu")
    g.add_edge(a.node_id, 0, b.node_id, 0, TensorInfo(None, None))
    HighlightNodesPass(names=["a"]).apply(g)
    dot = GraphvizRenderer().to_dot(g)
    assert f'fillcolor="{color_for_type("MyBrandNewOp")}"' in dot
    assert 'color="red", penwidth=3' in dot
    assert "b &lt;&amp;&gt; &quot;quoted&quot;" in dot  # HTML-escaped label
    assert '\\"quoted\\"' in dot  # DOT-escaped tooltip
    assert color_for_type("MyBrandNewOp") == color_for_type("MyBrandNewOp")


def test_clusters_from_visual_groups():
    g = Graph()
    a = g.add_node("layers.0/a", "Relu")
    b = g.add_node("layers.0/b", "Relu")
    g.add_edge(a.node_id, 0, b.node_id, 0)
    GroupScopesPass().apply(g)
    dot = GraphvizRenderer().to_dot(g)
    assert "subgraph cluster_0" in dot and 'newrank="true"' in dot
    plain = GraphvizRenderer(clusters=False).to_dot(g)
    assert "subgraph cluster" not in plain and "newrank" not in plain


def test_text_options():
    g = Graph()
    g.add_node("x" * 100, "Relu", {"alpha": "1", "beta": "2", "gamma": "3"})
    dot = GraphvizRenderer(max_text_length=10, max_attributes=2).to_dot(g)
    assert "xxxxxxxxx…" in dot and "1 more" in dot
    dot = GraphvizRenderer(show_names=False, show_attributes=False, show_ids=False).to_dot(g)
    assert "xxxx" not in dot.split("tooltip")[0] and "alpha" not in dot.split("tooltip")[0]


def test_invalid_render_options():
    with pytest.raises(ValueError):
        GraphvizRenderer(ports="sometimes")
    with pytest.raises(ValueError):
        GraphvizRenderer(rankdir="XY")


def test_missing_dot_executable(matmul_graph: Graph, tmp_path: Path):
    with pytest.raises(RenderError, match="not found"):
        GraphvizRenderer(dot_path=str(tmp_path / "no_dot.exe")).render(matmul_graph, tmp_path / "x.svg")


# ------------------------------------------------------------------ SVG output
@requires_dot
def test_svg_is_valid_and_reflects_highlight(shared_graph: Graph, tmp_path: Path):
    HideConstantsPass().apply(shared_graph)
    HighlightNodesPass(names=["mm1"]).apply(shared_graph)
    out = GraphvizRenderer().render(shared_graph, tmp_path / "nested" / "graph.svg")
    groups = _svg_groups(out)
    mm1 = shared_graph.nodes_by_name("mm1")[0].node_id
    mm0 = shared_graph.nodes_by_name("mm0")[0].node_id
    assert _node_shape_stroke(groups[f"node{mm1}"]) == "red"
    assert _node_shape_stroke(groups[f"node{mm0}"]) != "red"
    assert "MatMul" in _text(groups[f"node{mm0}"])
    assert "(shared:" in _text(groups[f"node{mm0}"])
    edge_groups = [k for k in groups if k.startswith("edge")]
    assert len(edge_groups) == shared_graph.num_edges
    assert sum(1 for k in groups if k.startswith("node")) == shared_graph.num_nodes


@requires_dot
def test_render_reports_graphviz_errors(matmul_graph: Graph, tmp_path: Path):
    renderer = GraphvizRenderer(output_format="not-a-format")
    with pytest.raises(RenderError, match="Graphviz failed"):
        renderer.render(matmul_graph, tmp_path / "x.out")


@requires_dot
def test_render_stats(matmul_graph: Graph, tmp_path: Path):
    renderer = GraphvizRenderer()
    renderer.render(matmul_graph, tmp_path / "g.svg")
    assert renderer.stats.dot_bytes > 0
    assert renderer.stats.layout_seconds > 0


def test_fast_layout_for_large_graphs():
    g = Graph()
    for i in range(5):
        g.add_node(f"n{i}", "Relu")
    assert "mclimit" not in GraphvizRenderer().to_dot(g)
    assert 'mclimit="0.1"' in GraphvizRenderer(large_graph_threshold=5).to_dot(g)
    # explicit attributes override the automatic ones
    dot = GraphvizRenderer(large_graph_threshold=5, graph_attributes={"mclimit": "1"}).to_dot(g)
    assert 'mclimit="1"' in dot and 'mclimit="0.1"' not in dot
    assert "mclimit" not in GraphvizRenderer(large_graph_threshold=0).to_dot(g)
