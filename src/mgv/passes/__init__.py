"""Transformation passes. Importing this package registers the built-in passes."""

from mgv.passes.base import PassConfigError
from mgv.passes.base import PassReport
from mgv.passes.base import Pipeline
from mgv.passes.base import TransformationPass
from mgv.passes.base import available_passes
from mgv.passes.base import build_options
from mgv.passes.base import create_pass
from mgv.passes.base import get_pass_class
from mgv.passes.base import register_pass
from mgv.passes.detach_fanout import DetachHighFanoutPass
from mgv.passes.fold_constant_subgraphs import FoldConstantSubgraphsPass
from mgv.passes.hide_constants import HideConstantsPass
from mgv.passes.highlight import HighlightNodesPass
from mgv.passes.scopes import CollapseScopesPass
from mgv.passes.scopes import GroupScopesPass
from mgv.passes.select_nodes import SelectNodesPass

__all__ = [
    "CollapseScopesPass",
    "DetachHighFanoutPass",
    "FoldConstantSubgraphsPass",
    "GroupScopesPass",
    "HideConstantsPass",
    "HighlightNodesPass",
    "PassConfigError",
    "PassReport",
    "Pipeline",
    "SelectNodesPass",
    "TransformationPass",
    "available_passes",
    "build_options",
    "create_pass",
    "get_pass_class",
    "register_pass",
]
