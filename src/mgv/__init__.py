"""mgv (model graph viewer): visualize neural network graphs with configurable transformation passes.

Typical use::

    from mgv import HideConstantsPass, HighlightNodesPass, visualize

    visualize("model.xml", "graph.svg", [HideConstantsPass(), HighlightNodesPass(names=["MatMul_1"])])
"""

from mgv.api import StageTimings
from mgv.api import VisualizationResult
from mgv.api import load_graph
from mgv.api import visualize
from mgv.graph import Edge
from mgv.graph import Graph
from mgv.graph import GraphError
from mgv.graph import Node
from mgv.graph import TensorInfo
from mgv.graph import VisualMetadata
from mgv.loaders import ModelLoader
from mgv.loaders import ModelLoadError
from mgv.loaders import OpenVINOLoader
from mgv.loaders import load_model
from mgv.loaders import register_loader
from mgv.passes import CollapseScopesPass
from mgv.passes import DetachHighFanoutPass
from mgv.passes import FoldConstantSubgraphsPass
from mgv.passes import GroupScopesPass
from mgv.passes import HideConstantsPass
from mgv.passes import HighlightNodesPass
from mgv.passes import PassConfigError
from mgv.passes import Pipeline
from mgv.passes import SelectNodesPass
from mgv.passes import TransformationPass
from mgv.passes import available_passes
from mgv.passes import create_pass
from mgv.passes import register_pass
from mgv.render import GraphRenderer
from mgv.render import GraphvizRenderer
from mgv.render import GraphvizRenderOptions
from mgv.render import RenderError

__version__ = "0.1.0"

__all__ = [
    "CollapseScopesPass",
    "DetachHighFanoutPass",
    "Edge",
    "FoldConstantSubgraphsPass",
    "Graph",
    "GraphError",
    "GraphRenderer",
    "GraphvizRenderOptions",
    "GraphvizRenderer",
    "GroupScopesPass",
    "HideConstantsPass",
    "HighlightNodesPass",
    "ModelLoadError",
    "ModelLoader",
    "Node",
    "OpenVINOLoader",
    "PassConfigError",
    "Pipeline",
    "RenderError",
    "SelectNodesPass",
    "StageTimings",
    "TensorInfo",
    "TransformationPass",
    "VisualMetadata",
    "VisualizationResult",
    "available_passes",
    "create_pass",
    "load_graph",
    "load_model",
    "register_loader",
    "register_pass",
    "visualize",
]
