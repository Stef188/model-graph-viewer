"""High-level Python API: load -> transform -> render, with per-stage timings."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

from mgv.graph import Graph
from mgv.loaders import ModelLoadError
from mgv.loaders import get_loader
from mgv.loaders import load_model
from mgv.passes import PassReport
from mgv.passes import Pipeline
from mgv.passes import TransformationPass
from mgv.render import GraphRenderer
from mgv.render import GraphvizRenderer


@dataclass
class StageTimings:
    load_seconds: float = 0.0
    transform_seconds: float = 0.0
    render_seconds: float = 0.0

    @property
    def total_seconds(self) -> float:
        return self.load_seconds + self.transform_seconds + self.render_seconds


@dataclass
class VisualizationResult:
    output_path: Path
    graph: Graph
    nodes_loaded: int
    edges_loaded: int
    timings: StageTimings
    pass_reports: list[PassReport] = field(default_factory=list)


def load_graph(model: str | Path | Graph | Any, format_name: str | None = None) -> Graph:
    """Load a model file or framework model object into the intermediate graph.

    ``model`` may be a path (format picked by extension or ``format_name``), an
    already-built :class:`Graph`, or a framework object such as ``openvino.Model``
    (requires ``format_name`` unless it is an OpenVINO model).
    """
    if isinstance(model, Graph):
        return model
    if isinstance(model, (str, Path)):
        return load_model(model, format_name)
    loader = get_loader(format_name=format_name or "openvino")
    try:
        return loader.load(model)
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"Could not convert {type(model).__name__} with the {loader.format_name} loader: {exc}"
        ) from exc


def visualize(
    model: str | Path | Graph | Any,
    output_path: str | Path,
    passes: Pipeline | Iterable[TransformationPass] = (),
    *,
    renderer: GraphRenderer | None = None,
    format_name: str | None = None,
    validate: bool = False,
) -> VisualizationResult:
    """Load ``model``, apply ``passes`` in order and render the result to ``output_path``.

    The source model is never modified. When ``model`` is a Graph it is transformed in
    place; pass ``graph.copy()`` to keep the original.
    """
    timings = StageTimings()
    start = time.perf_counter()
    graph = load_graph(model, format_name)
    timings.load_seconds = time.perf_counter() - start
    nodes_loaded, edges_loaded = graph.num_nodes, graph.num_edges

    pipeline = passes if isinstance(passes, Pipeline) else Pipeline(passes)
    start = time.perf_counter()
    graph = pipeline.run(graph, validate=validate)
    timings.transform_seconds = time.perf_counter() - start

    renderer = renderer or GraphvizRenderer()
    start = time.perf_counter()
    written = renderer.render(graph, output_path)
    timings.render_seconds = time.perf_counter() - start
    return VisualizationResult(written, graph, nodes_loaded, edges_loaded, timings, list(pipeline.reports))
