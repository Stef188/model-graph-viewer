"""OpenVINO IR (.xml + .bin) loader.

All OpenVINO-specific code lives in this module. ``openvino`` is imported lazily so the
rest of the library (graph, passes, renderer) works without it installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

from mgv.graph import Dimension
from mgv.graph import Graph
from mgv.graph import TensorInfo
from mgv.loaders.base import ModelLoader
from mgv.loaders.base import ModelLoadError
from mgv.loaders.base import register_loader

if TYPE_CHECKING:  # pragma: no cover
    import openvino as ov

# Element types OpenVINO reports when the type is not known.
_UNKNOWN_ELEMENT_TYPES = {"dynamic", "undefined", ""}


def _import_openvino() -> Any:
    try:
        import openvino
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ModelLoadError("Loading OpenVINO models requires the 'openvino' package: pip install openvino") from exc
    return openvino


def _format_attribute(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_attribute(v) for v in value) + "]"
    return str(value)


def tensor_info_from_output(output: Any) -> TensorInfo:
    """Build TensorInfo from an ``openvino.Output`` (element type + partial shape)."""
    type_name = output.get_element_type().get_type_name()
    dtype = None if type_name in _UNKNOWN_ELEMENT_TYPES else type_name
    partial_shape = output.get_partial_shape()
    if partial_shape.rank.is_dynamic:
        return TensorInfo(dtype=dtype, shape=None)
    dims: list[Dimension] = [d.get_length() if d.is_static else str(d) for d in partial_shape]
    return TensorInfo(dtype=dtype, shape=tuple(dims))


@register_loader
class OpenVINOLoader(ModelLoader):
    """Loads OpenVINO IR files or ``openvino.Model`` objects.

    The model is only read: no operation, input or output of the model is modified.
    Constant tensor values are never copied into the graph (only type and shape).
    """

    format_name = "openvino"
    extensions = (".xml",)

    def load(self, model: str | Path | ov.Model) -> Graph:
        ov = _import_openvino()
        if isinstance(model, (str, Path)):
            path = Path(model)
            ov_model = self._read(ov, path)
            graph = self.convert(ov_model)
            graph.metadata["source"] = str(path)
            return graph
        if isinstance(model, ov.Model):
            return self.convert(model)
        raise ModelLoadError(f"OpenVINOLoader expects a path or openvino.Model, got {type(model).__name__}")

    @staticmethod
    def _read(ov: Any, path: Path) -> ov.Model:
        if not path.is_file():
            raise ModelLoadError(f"Model file not found: {path}")
        if path.suffix.lower() != ".xml":
            raise ModelLoadError(f"OpenVINO IR models must be .xml files, got {path.name!r}")
        weights = path.with_suffix(".bin")
        try:
            if weights.is_file():
                return ov.Core().read_model(str(path), str(weights))
            # A model without Constants has no .bin; any other model fails below with
            # OpenVINO's message, which we extend with a hint about the missing file.
            return ov.Core().read_model(str(path))
        except Exception as exc:  # OpenVINO raises RuntimeError subclasses
            first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            hint = "" if weights.is_file() else f" (weights file {weights.name!r} was not found next to the .xml)"
            raise ModelLoadError(f"Failed to read OpenVINO model {str(path)!r}{hint}: {first_line}") from exc

    @staticmethod
    def convert(ov_model: ov.Model) -> Graph:
        """Convert an in-memory ``openvino.Model`` to a Graph (read-only traversal)."""
        graph = Graph(name=ov_model.get_friendly_name())
        graph.metadata["format"] = "openvino"

        # get_name() is unique per node (friendly names may repeat), so it is used to map
        # OpenVINO nodes to graph node ids. Ordered ops are topologically sorted and
        # include sinks (e.g. Assign in stateful models).
        id_by_unique_name: dict[str, int] = {}
        ordered_ops = ov_model.get_ordered_ops()
        for op in ordered_ops:
            attributes = {key: _format_attribute(value) for key, value in op.get_attributes().items()}
            node = graph.add_node(op.get_friendly_name(), op.get_type_name(), attributes)
            id_by_unique_name[op.get_name()] = node.node_id

        for op in ordered_ops:
            dst = id_by_unique_name[op.get_name()]
            for model_input in op.inputs():
                source = model_input.get_source_output()
                src = id_by_unique_name.get(source.get_node().get_name())
                if src is None:  # pragma: no cover - would indicate an inconsistent model
                    raise ModelLoadError(f"Operation {op.get_friendly_name()!r} has an input from an unknown node")
                graph.add_edge(src, source.get_index(), dst, model_input.get_index(), tensor_info_from_output(source))

        for parameter in ov_model.get_parameters():
            graph.mark_input(id_by_unique_name[parameter.get_name()])
        for result in ov_model.get_results():
            graph.mark_output(id_by_unique_name[result.get_name()])
        return graph
