"""Model loader interface and registry.

A loader turns a model file (or an in-memory model object) into a :class:`Graph`.
Support for a new format is added by subclassing :class:`ModelLoader` and decorating
the class with :func:`register_loader`; nothing else in the library needs to change.
"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from pathlib import Path
from typing import Any
from typing import ClassVar

from mgv.graph import Graph


class ModelLoadError(Exception):
    """Raised when a model cannot be loaded or converted."""


class ModelLoader(ABC):
    """Converts a model of one framework into the intermediate :class:`Graph`."""

    #: Short format name used in messages and for explicit selection (e.g. "openvino").
    format_name: ClassVar[str]
    #: File extensions (lower case, with dot) this loader accepts.
    extensions: ClassVar[tuple[str, ...]]

    @abstractmethod
    def load(self, model: str | Path | Any) -> Graph:
        """Load ``model`` (a path or a framework model object) and build a Graph."""

    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions


_LOADERS: dict[str, type[ModelLoader]] = {}


def register_loader(cls: type[ModelLoader]) -> type[ModelLoader]:
    """Class decorator that makes a loader available to :func:`load_model`."""
    if cls.format_name in _LOADERS and _LOADERS[cls.format_name] is not cls:
        raise ValueError(f"A loader for format {cls.format_name!r} is already registered")
    _LOADERS[cls.format_name] = cls
    return cls


def available_formats() -> dict[str, tuple[str, ...]]:
    """Mapping of registered format names to their file extensions."""
    return {name: cls.extensions for name, cls in _LOADERS.items()}


def get_loader(path: str | Path | None = None, format_name: str | None = None) -> ModelLoader:
    """Pick a loader explicitly by ``format_name`` or by the file extension of ``path``."""
    if format_name is not None:
        try:
            return _LOADERS[format_name]()
        except KeyError:
            known = ", ".join(sorted(_LOADERS)) or "none"
            raise ModelLoadError(f"Unknown model format {format_name!r} (known: {known})") from None
    if path is None:
        raise ModelLoadError("Either a model path or a format name is required")
    path = Path(path)
    for cls in _LOADERS.values():
        loader = cls()
        if loader.can_load(path):
            return loader
    supported = ", ".join(f"{ext} ({name})" for name, exts in available_formats().items() for ext in exts)
    raise ModelLoadError(f"Unsupported model file {str(path)!r}: expected one of {supported}")


def load_model(path: str | Path, format_name: str | None = None) -> Graph:
    """Load a model file into a Graph using the matching registered loader."""
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"Model file not found: {path}")
    if not path.is_file():
        raise ModelLoadError(f"Model path is not a file: {path}")
    return get_loader(path, format_name).load(path)
