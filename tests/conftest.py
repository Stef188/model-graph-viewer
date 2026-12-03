from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from mgv.graph import Graph
from mgv.graph import TensorInfo
from mgv.render import RenderError
from mgv.render import find_dot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))


def _dot_available() -> bool:
    try:
        find_dot()
    except RenderError:
        return False
    return True


requires_dot = pytest.mark.skipif(not _dot_available(), reason="Graphviz 'dot' executable not found")


@pytest.fixture(scope="session")
def toy_models(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The example OpenVINO models saved as IR in a temporary directory."""
    import toy_models as toy

    directory = tmp_path_factory.mktemp("toy_models")
    return {path.stem: path for path in toy.save_all(directory)}


@pytest.fixture
def copy_model(tmp_path: Path):
    """Copy an IR model (.xml + .bin) into tmp_path, optionally without its .bin."""

    def _copy(xml: Path, with_bin: bool = True) -> Path:
        target = tmp_path / xml.name
        shutil.copy(xml, target)
        if with_bin:
            shutil.copy(xml.with_suffix(".bin"), target.with_suffix(".bin"))
        return target

    return _copy


F32 = "f32"


def make_matmul_graph() -> Graph:
    """Input -> MatMul(Constant W) -> Output, the example of the assignment."""
    g = Graph("matmul")
    x = g.add_node("input", "Parameter")
    w = g.add_node("weight", "Constant")
    mm = g.add_node("matmul", "MatMul")
    out = g.add_node("output", "Result")
    g.mark_input(x.node_id)
    g.mark_output(out.node_id)
    g.add_edge(x.node_id, 0, mm.node_id, 0, TensorInfo(F32, (1, 768)))
    g.add_edge(w.node_id, 0, mm.node_id, 1, TensorInfo(F32, (1024, 768)))
    g.add_edge(mm.node_id, 0, out.node_id, 0, TensorInfo(F32, (1, 1024)))
    return g


def make_shared_constant_graph() -> Graph:
    """One Constant feeding two MatMuls plus an Add; an unshared bias; a Split with 2 outputs."""
    g = Graph("shared")
    x = g.add_node("x", "Parameter")
    split = g.add_node("split", "Split", {"num_splits": "2"})
    axis = g.add_node("axis", "Constant")
    w = g.add_node("w", "Constant")
    mm0 = g.add_node("mm0", "MatMul")
    mm1 = g.add_node("mm1", "MatMul")
    bias = g.add_node("bias", "Constant")
    add = g.add_node("add", "Add")
    out = g.add_node("out", "Result")
    g.mark_input(x.node_id)
    g.mark_output(out.node_id)
    g.add_edge(x.node_id, 0, split.node_id, 0, TensorInfo(F32, ("?", 8)))
    g.add_edge(axis.node_id, 0, split.node_id, 1, TensorInfo("i64", ()))
    g.add_edge(split.node_id, 0, mm0.node_id, 0, TensorInfo(F32, ("?", 4)))
    g.add_edge(split.node_id, 1, mm1.node_id, 0, TensorInfo(F32, ("?", 4)))
    g.add_edge(w.node_id, 0, mm0.node_id, 1, TensorInfo(F32, (4, 4)))
    g.add_edge(w.node_id, 0, mm1.node_id, 1, TensorInfo(F32, (4, 4)))
    g.add_edge(mm0.node_id, 0, add.node_id, 0, TensorInfo(F32, ("?", 4)))
    g.add_edge(mm1.node_id, 0, add.node_id, 1, TensorInfo(F32, ("?", 4)))
    g.add_edge(bias.node_id, 0, add.node_id, 2, TensorInfo(F32, (4,)))
    g.add_edge(add.node_id, 0, out.node_id, 0, TensorInfo(F32, ("?", 4)))
    return g


@pytest.fixture
def matmul_graph() -> Graph:
    return make_matmul_graph()


@pytest.fixture
def shared_graph() -> Graph:
    return make_shared_constant_graph()
