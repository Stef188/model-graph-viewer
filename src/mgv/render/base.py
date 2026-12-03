"""Renderer interface."""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from pathlib import Path

from mgv.graph import Graph


class RenderError(Exception):
    """Raised when a graph cannot be rendered or written."""


class GraphRenderer(ABC):
    """Turns a Graph into an output file (e.g. SVG)."""

    @abstractmethod
    def render(self, graph: Graph, output_path: str | Path) -> Path:
        """Render ``graph`` to ``output_path`` and return the written path."""
