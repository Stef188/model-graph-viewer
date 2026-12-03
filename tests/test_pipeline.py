from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

import pytest

from mgv.graph import Graph
from mgv.passes import HideConstantsPass
from mgv.passes import HighlightNodesPass
from mgv.passes import PassConfigError
from mgv.passes import Pipeline
from mgv.passes import TransformationPass
from mgv.passes import available_passes
from mgv.passes import build_options
from mgv.passes import create_pass
from mgv.passes.base import _PASSES
from mgv.passes.base import register_pass


class RecordingPass(TransformationPass):
    """Appends its label to graph.metadata["order"]."""

    name = "test-recording"

    @dataclass
    class Options:
        label: str = "x"

    def apply(self, graph: Graph) -> Graph:
        graph.metadata["order"] = graph.metadata.get("order", "") + self.options.label
        return graph


def test_passes_run_in_given_order():
    g = Graph()
    Pipeline([RecordingPass(label="a"), RecordingPass(label="b"), RecordingPass(label="c")]).run(g)
    assert g.metadata["order"] == "abc"


def test_disable_and_enable():
    g = Graph()
    pipeline = Pipeline([RecordingPass(label="a"), HighlightNodesPass(names=["x"])])
    pipeline.disable("test-recording")
    pipeline.run(g)
    assert "order" not in g.metadata
    assert [r.name for r in pipeline.reports] == ["highlight"]
    pipeline.enable("test-recording").run(g)
    assert g.metadata["order"] == "a"
    with pytest.raises(PassConfigError):
        pipeline.disable("missing")


def test_order_matters_highlight_then_hide(shared_graph: Graph):
    """Highlighting a Constant before hiding it leaves no highlighted node; the other order keeps it."""
    hide_first = shared_graph.copy()
    Pipeline([HighlightNodesPass(names=["w", "mm0"]), HideConstantsPass()]).run(shared_graph, validate=True)
    assert {n.name for n in shared_graph.nodes if n.visual.border_color} == {"mm0"}

    Pipeline([HideConstantsPass(), HighlightNodesPass(names=["w", "mm0"])]).run(hide_first, validate=True)
    assert {n.name for n in hide_first.nodes if n.visual.border_color} == {"mm0"}


def test_sequential_passes_keep_graph_valid_and_report(shared_graph: Graph):
    pipeline = Pipeline([HideConstantsPass(), HighlightNodesPass(names=["add"])])
    result = pipeline.run(shared_graph, validate=True)
    result.validate()
    assert [r.name for r in pipeline.reports] == ["hide-constants", "highlight"]
    first = pipeline.reports[0]
    assert (first.nodes_before, first.nodes_after) == (9, 6)
    assert (first.edges_before, first.edges_after) == (10, 6)
    assert all(r.seconds >= 0 for r in pipeline.reports)


def test_from_config_with_options_and_disabled_entries(shared_graph: Graph):
    pipeline = Pipeline.from_config(
        [
            {"pass": "hide-constants", "options": {"keep-for": "Split"}},
            {"pass": "highlight", "options": {"names": ["mm1"], "color": "blue"}},
            {"pass": "highlight", "options": {"names": "add"}, "enabled": False},
        ]
    )
    assert len(pipeline) == 3 and len(pipeline.passes) == 2
    pipeline.run(shared_graph)
    assert {n.name: n.visual.border_color for n in shared_graph.nodes if n.visual.border_color} == {"mm1": "blue"}
    assert shared_graph.nodes_by_name("axis")  # kept for Split


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ([{"pass": "nope"}], "Unknown pass"),
        ([{"pass": "highlight", "options": {"bogus": 1}}], "has no option"),
        ([{"pass": "highlight", "options": {"regex": "maybe"}}], "expected true/false"),
        ([{"options": {}}], "'pass' key"),
        ([{"pass": "highlight", "extra": 1}], "unknown keys"),
        ([{"pass": "highlight", "options": ["names"]}], "must be a mapping"),
    ],
)
def test_invalid_config(config, message):
    with pytest.raises(PassConfigError, match=message):
        Pipeline.from_config(config)


def test_option_conversion_from_strings():
    options = build_options(HighlightNodesPass, {"names": "a, b ,c", "regex": "yes"})
    assert options.names == ["a", "b", "c"] and options.regex is True
    assert create_pass("hide-constants", {"constant_types": "Constant,Initializer"}).options.constant_types == [
        "Constant",
        "Initializer",
    ]


def test_register_custom_pass_without_touching_other_components(shared_graph: Graph):
    @register_pass
    class RemoveResults(TransformationPass):
        name = "test-remove-results"
        description = "test only"

        @dataclass
        class Options:
            types: list[str] = field(default_factory=lambda: ["Result"])

        def apply(self, graph: Graph) -> Graph:
            for node in [n for n in graph.nodes if n.op_type in self.options.types]:
                graph.remove_node(node.node_id)
            return graph

    try:
        assert "test-remove-results" in available_passes()
        Pipeline.from_config([{"pass": "test-remove-results"}]).run(shared_graph, validate=True)
        assert shared_graph.nodes_of_type("Result") == []
        with pytest.raises(ValueError, match="already registered"):

            @register_pass
            class Duplicate(RemoveResults):
                name = "test-remove-results"
    finally:
        _PASSES.pop("test-remove-results", None)


def test_options_object_and_kwargs_are_exclusive():
    with pytest.raises(PassConfigError):
        HighlightNodesPass(HighlightNodesPass.Options(), names=["a"])
