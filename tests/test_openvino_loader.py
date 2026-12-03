from __future__ import annotations

from pathlib import Path

import openvino as ov
import pytest
import toy_models as toy

from mgv import HideConstantsPass
from mgv import HighlightNodesPass
from mgv import Pipeline
from mgv.graph import Graph
from mgv.loaders import ModelLoadError
from mgv.loaders import OpenVINOLoader
from mgv.loaders import get_loader
from mgv.loaders import load_model


def _by_name(graph: Graph, name: str):
    nodes = graph.nodes_by_name(name)
    assert len(nodes) == 1, f"expected one node named {name!r}, got {len(nodes)}"
    return nodes[0]


def test_starter_model_structure(toy_models: dict[str, Path]):
    g = load_model(toy_models["starter"])
    g.validate()
    assert g.num_nodes == 6 and g.num_edges == 5
    assert sorted(n.op_type for n in g.nodes) == ["Add", "Constant", "Constant", "MatMul", "Parameter", "Result"]
    matmul = _by_name(g, "matmul")
    assert matmul.attributes == {"transpose_a": "false", "transpose_b": "false"}
    inputs = {e.dst_port: (g.node(e.src).name, e.src_port, str(e.tensor)) for e in g.in_edges(matmul.node_id)}
    assert inputs == {0: ("input", 0, "fp32[1, 768]"), 1: ("weight", 0, "fp32[768, 1024]")}
    assert [g.node(i).name for i in g.inputs] == ["input"]
    assert [g.node(i).name for i in g.outputs] == ["output"]
    assert g.metadata["format"] == "openvino"


def test_edge_cases_model(toy_models: dict[str, Path]):
    g = load_model(toy_models["edge_cases"])
    g.validate()

    split = _by_name(g, "split")
    add = next(n for n in g.nodes_by_name("dup") if n.op_type == "Add")
    matmul = _by_name(g, "matmul")
    # Split.out1 -> Add.in0 and Split.out0 -> MatMul.in0 (port mapping preserved)
    assert g.input_edge(add.node_id, 0).src == split.node_id
    assert g.input_edge(add.node_id, 0).src_port == 1
    assert g.input_edge(add.node_id, 1).src == matmul.node_id
    assert g.input_edge(matmul.node_id, 0).src_port == 0

    # Duplicate names are kept as separate nodes.
    assert sorted(n.op_type for n in g.nodes_by_name("dup")) == ["Add", "Multiply"]

    # Two edges between Add and Multiply.
    multiply = next(n for n in g.nodes_by_name("dup") if n.op_type == "Multiply")
    assert [e.dst_port for e in g.edges_between(add.node_id, multiply.node_id)] == [0, 1]

    # Shared constant has two consumers.
    shared = _by_name(g, "shared_weight")
    assert sorted(g.node(e.dst).name for e in g.out_edges(shared.node_id)) == ["matmul", "matmul_y"]

    # Dynamic and bounded dimensions.
    assert g.input_edge(split.node_id, 0).tensor.shape == ("?", 8)
    matmul_y = _by_name(g, "matmul_y")
    assert g.input_edge(matmul_y.node_id, 0).tensor.shape == ("1..16", 4)

    # Two model inputs and outputs.
    assert sorted(g.node(i).name for i in g.inputs) == ["x", "y"]
    assert sorted(g.node(i).name for i in g.outputs) == ["out_main", "out_y"]


def test_constant_values_are_not_copied(toy_models: dict[str, Path]):
    g = load_model(toy_models["starter"])
    for node in g.nodes_of_type("Constant"):
        assert set(node.attributes) <= {"element_type", "shape"}


def test_load_from_model_object_does_not_modify_model():
    model = toy.edge_case_model()
    before = [(op.get_friendly_name(), op.get_type_name(), len(op.inputs())) for op in model.get_ordered_ops()]
    graph = OpenVINOLoader().load(model)
    Pipeline([HideConstantsPass(), HighlightNodesPass(names=["dup"])]).run(graph)
    after = [(op.get_friendly_name(), op.get_type_name(), len(op.inputs())) for op in model.get_ordered_ops()]
    assert before == after
    assert graph.num_nodes < len(before)


def test_file_is_not_modified(toy_models: dict[str, Path], copy_model):
    xml = copy_model(toy_models["starter"])
    content = xml.read_bytes(), xml.with_suffix(".bin").read_bytes()
    graph = load_model(xml)
    HideConstantsPass().apply(graph)
    assert (xml.read_bytes(), xml.with_suffix(".bin").read_bytes()) == content


def test_missing_file():
    with pytest.raises(ModelLoadError, match="not found"):
        load_model("does_not_exist.xml")


def test_unsupported_extension(tmp_path: Path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"\x00")
    with pytest.raises(ModelLoadError, match="Unsupported model file"):
        load_model(path)


def test_invalid_xml(tmp_path: Path):
    path = tmp_path / "broken.xml"
    path.write_text("<net><layers><layer id='0'", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Failed to read OpenVINO model"):
        load_model(path)


def test_missing_weights_file(toy_models: dict[str, Path], copy_model):
    xml = copy_model(toy_models["starter"], with_bin=False)
    with pytest.raises(ModelLoadError, match=r"weights file 'starter\.bin' was not found"):
        load_model(xml)


def test_unknown_format_name():
    with pytest.raises(ModelLoadError, match="Unknown model format"):
        get_loader(format_name="caffe")


def test_wrong_object_type():
    with pytest.raises(ModelLoadError, match=r"expects a path or openvino\.Model"):
        OpenVINOLoader().load(42)


def test_model_without_constants_loads_without_bin(tmp_path: Path):
    import openvino.opset13 as ops

    x = ops.parameter([2], ov.Type.f32, name="x")
    model = ov.Model([ops.result(ops.relu(x, name="relu"), name="out")], [x], "no_weights")
    xml = tmp_path / "no_weights.xml"
    ov.save_model(model, xml)
    xml.with_suffix(".bin").unlink(missing_ok=True)
    g = load_model(xml)
    assert [n.op_type for n in g.nodes] == ["Parameter", "Relu", "Result"]
