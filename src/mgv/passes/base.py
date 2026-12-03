"""Transformation pass interface, registry and pipeline.

A pass is a class with a ``name``, an ``Options`` dataclass and an ``apply`` method that
transforms a :class:`Graph`. Registering it with :func:`register_pass` makes it
available by name to the pipeline configuration and the CLI (whose options are
generated from the ``Options`` dataclass), without touching the loader or renderer.
"""

from __future__ import annotations

import dataclasses
import time
import types
import typing
from abc import ABC
from abc import abstractmethod
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from typing import ClassVar

from mgv.graph import Graph


class PassConfigError(Exception):
    """Raised for unknown passes or invalid pass options."""


@dataclass
class NoOptions:
    """Options for passes that take none."""


class TransformationPass(ABC):
    """Base class of graph transformation passes.

    Passes modify the given graph in place and return it (returning a different graph
    object is allowed too); they never see framework model objects. Use
    ``graph.copy()`` beforehand when the untransformed graph is still needed.
    """

    #: Registry/CLI name, e.g. "hide-constants".
    name: ClassVar[str]
    #: One-line description shown by ``--list-passes``.
    description: ClassVar[str] = ""
    #: Dataclass describing the pass options; every field needs a default.
    Options: ClassVar[type] = NoOptions

    def __init__(self, options: Any | None = None, **kwargs: Any) -> None:
        if options is not None and kwargs:
            raise PassConfigError(f"{self.name}: pass either an Options object or keyword options, not both")
        if options is None:
            try:
                options = self.Options(**kwargs)
            except TypeError as exc:
                raise PassConfigError(f"{self.name}: {exc}") from None
        self.options = options
        self.validate_options()

    def validate_options(self) -> None:  # noqa: B027 - optional hook, intentionally empty
        """Override to reject invalid option values with a PassConfigError."""

    @abstractmethod
    def apply(self, graph: Graph) -> Graph:
        """Transform ``graph`` and return the result."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.options!r})"


_PASSES: dict[str, type[TransformationPass]] = {}


def register_pass(cls: type[TransformationPass]) -> type[TransformationPass]:
    """Class decorator that makes a pass available by its ``name``."""
    if not dataclasses.is_dataclass(cls.Options):
        raise TypeError(f"{cls.__name__}.Options must be a dataclass")
    if cls.name in _PASSES and _PASSES[cls.name] is not cls:
        raise ValueError(f"A pass named {cls.name!r} is already registered")
    _PASSES[cls.name] = cls
    return cls


def available_passes() -> dict[str, type[TransformationPass]]:
    return dict(_PASSES)


def get_pass_class(name: str) -> type[TransformationPass]:
    try:
        return _PASSES[name]
    except KeyError:
        known = ", ".join(sorted(_PASSES))
        raise PassConfigError(f"Unknown pass {name!r}. Available passes: {known}") from None


# --------------------------------------------------------------- option parsing
def option_fields(pass_cls: type[TransformationPass]) -> list[dataclasses.Field]:
    return list(dataclasses.fields(pass_cls.Options))


def _resolved_types(options_cls: type) -> dict[str, Any]:
    return typing.get_type_hints(options_cls)


def _strip_optional(tp: Any) -> Any:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def convert_option_value(tp: Any, raw: Any, *, context: str) -> Any:
    """Convert a raw (usually string) value to the annotated option type."""
    tp = _strip_optional(tp)
    origin = typing.get_origin(tp)
    if origin in (list, tuple, set, frozenset, Sequence):
        (item_type, *_) = typing.get_args(tp) or (str,)
        if isinstance(raw, str):
            items: Iterable[Any] = [item.strip() for item in raw.split(",") if item.strip()]
        elif isinstance(raw, Iterable):
            items = raw
        else:
            raise PassConfigError(f"{context}: expected a list, got {raw!r}")
        values = [convert_option_value(item_type, item, context=context) for item in items]
        return values if origin in (list, Sequence) else origin(values)
    if tp is bool:
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
        raise PassConfigError(f"{context}: expected true/false, got {raw!r}")
    if tp in (int, float):
        try:
            return tp(raw)
        except (TypeError, ValueError):
            raise PassConfigError(f"{context}: expected {tp.__name__}, got {raw!r}") from None
    if tp is str:
        return str(raw)
    return raw


def build_options(pass_cls: type[TransformationPass], raw_options: Mapping[str, Any]) -> Any:
    """Create ``pass_cls.Options`` from a mapping of option names to raw values.

    Option names may use dashes or underscores (``max-rank`` == ``max_rank``).
    """
    hints = _resolved_types(pass_cls.Options)
    valid = {f.name for f in dataclasses.fields(pass_cls.Options)}
    kwargs: dict[str, Any] = {}
    for key, raw in raw_options.items():
        attr = key.replace("-", "_")
        if attr not in valid:
            known = ", ".join(sorted(n.replace("_", "-") for n in valid)) or "none"
            raise PassConfigError(f"Pass {pass_cls.name!r} has no option {key!r} (options: {known})")
        kwargs[attr] = convert_option_value(hints[attr], raw, context=f"{pass_cls.name}.{key}")
    return pass_cls.Options(**kwargs)


def create_pass(name: str, options: Mapping[str, Any] | None = None) -> TransformationPass:
    """Instantiate a registered pass by name with raw option values."""
    pass_cls = get_pass_class(name)
    return pass_cls(build_options(pass_cls, options or {}))


# --------------------------------------------------------------------- pipeline
@dataclass
class PassReport:
    name: str
    seconds: float
    nodes_before: int
    nodes_after: int
    edges_before: int
    edges_after: int


@dataclass
class _Entry:
    transformation: TransformationPass
    enabled: bool = True


class Pipeline:
    """Ordered list of passes; each can be enabled or disabled individually."""

    def __init__(self, passes: Iterable[TransformationPass] = ()) -> None:
        self.entries: list[_Entry] = [_Entry(p) for p in passes]
        #: Per-pass timing and size statistics of the last :meth:`run`.
        self.reports: list[PassReport] = []

    @classmethod
    def from_config(cls, config: Iterable[Mapping[str, Any]]) -> Pipeline:
        """Build from ``[{"pass": name, "options": {...}, "enabled": bool}, ...]``."""
        pipeline = cls()
        for index, item in enumerate(config):
            if not isinstance(item, Mapping) or "pass" not in item:
                raise PassConfigError(f"Pipeline entry #{index} must be a mapping with a 'pass' key")
            unknown = set(item) - {"pass", "options", "enabled"}
            if unknown:
                raise PassConfigError(f"Pipeline entry #{index} has unknown keys: {', '.join(sorted(unknown))}")
            options = item.get("options") or {}
            if not isinstance(options, Mapping):
                raise PassConfigError(f"Pipeline entry #{index}: 'options' must be a mapping")
            pipeline.add(create_pass(str(item["pass"]), options), enabled=bool(item.get("enabled", True)))
        return pipeline

    def add(self, transformation: TransformationPass, *, enabled: bool = True) -> Pipeline:
        self.entries.append(_Entry(transformation, enabled))
        return self

    def set_enabled(self, name: str, enabled: bool) -> Pipeline:
        """Enable or disable every pass with the given name."""
        matched = [e for e in self.entries if e.transformation.name == name]
        if not matched:
            raise PassConfigError(f"Pipeline has no pass named {name!r}")
        for entry in matched:
            entry.enabled = enabled
        return self

    def enable(self, name: str) -> Pipeline:
        return self.set_enabled(name, True)

    def disable(self, name: str) -> Pipeline:
        return self.set_enabled(name, False)

    @property
    def passes(self) -> list[TransformationPass]:
        """The enabled passes, in execution order."""
        return [e.transformation for e in self.entries if e.enabled]

    def run(self, graph: Graph, *, validate: bool = False) -> Graph:
        """Apply the enabled passes in order. ``validate`` checks the graph after each pass."""
        self.reports = []
        for transformation in self.passes:
            nodes_before, edges_before = graph.num_nodes, graph.num_edges
            start = time.perf_counter()
            graph = transformation.apply(graph)
            elapsed = time.perf_counter() - start
            if validate:
                graph.validate()
            self.reports.append(
                PassReport(transformation.name, elapsed, nodes_before, graph.num_nodes, edges_before, graph.num_edges)
            )
        return graph

    def __len__(self) -> int:
        return len(self.entries)
