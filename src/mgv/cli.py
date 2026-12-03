"""Command-line interface built on the Python API.

Pass options are generated from each registered pass's ``Options`` dataclass as
``--<pass-name>-<option-name>`` (e.g. ``--highlight-names``), so new passes get CLI
options automatically.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import typing
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mgv.api import visualize
from mgv.graph import GraphError
from mgv.loaders import ModelLoadError
from mgv.loaders import available_formats
from mgv.passes import PassConfigError
from mgv.passes import Pipeline
from mgv.passes import TransformationPass
from mgv.passes import available_passes
from mgv.passes import build_options
from mgv.passes import get_pass_class
from mgv.passes.highlight import HighlightNodesPass
from mgv.render import GraphvizRenderer
from mgv.render import GraphvizRenderOptions
from mgv.render import RenderError

PROG = "model-graph-viewer"


def _option_dest(pass_name: str, field_name: str) -> str:
    return f"pass_opt__{pass_name.replace('-', '_')}__{field_name}"


def _field_help(pass_cls: type[TransformationPass], field: dataclasses.Field) -> str:
    hint = typing.get_type_hints(pass_cls.Options)[field.name]
    origin = typing.get_origin(hint)
    kind = "comma-separated list" if origin in (list, tuple, set) else getattr(hint, "__name__", str(hint))
    if field.default is not dataclasses.MISSING:
        default: Any = field.default
    elif field.default_factory is not dataclasses.MISSING:
        default = field.default_factory()
    else:
        default = None
    if isinstance(default, list):
        default = ",".join(map(str, default)) or "none"
    return f"[{pass_cls.name}] {kind}, default: {default}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Render a neural network graph to SVG, optionally simplified by transformation passes.",
        epilog=(
            "examples:\n"
            f"  {PROG} --model model.xml --output graph.svg\n"
            f"  {PROG} --model model.xml --output simple.svg --passes hide-constants,highlight "
            "--highlight-names MatMul_12,Add_3\n"
            f"  {PROG} --list-passes"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    io = parser.add_argument_group("input/output")
    io.add_argument("-m", "--model", type=Path, help="model file (OpenVINO IR .xml)")
    io.add_argument("-o", "--output", type=Path, help="output file (default: <model name>.svg)")
    io.add_argument("--input-format", choices=sorted(available_formats()), help="force a model format")
    io.add_argument("--dot-output", type=Path, help="also write the generated Graphviz DOT source here")

    passes = parser.add_argument_group("transformation passes")
    passes.add_argument(
        "-p",
        "--passes",
        default="",
        help="comma-separated passes applied in this order (default: none). See --list-passes",
    )
    passes.add_argument("--config", type=Path, help="JSON file with a pass pipeline (see README)")
    passes.add_argument(
        "--disable",
        default="",
        metavar="PASSES",
        help="comma-separated passes to skip (useful with --config)",
    )
    passes.add_argument("--list-passes", action="store_true", help="list available passes and their options")
    passes.add_argument("--validate", action="store_true", help="check graph consistency after each pass")

    for pass_name, pass_cls in sorted(available_passes().items()):
        for field in dataclasses.fields(pass_cls.Options):
            passes.add_argument(
                f"--{pass_name}-{field.name.replace('_', '-')}",
                dest=_option_dest(pass_name, field.name),
                default=None,
                metavar="VALUE",
                help=_field_help(pass_cls, field),
            )

    render = parser.add_argument_group("rendering")
    render.add_argument("--rankdir", default="TB", choices=["TB", "LR", "BT", "RL"], help="layout direction")
    render.add_argument("--ports", default="auto", choices=["auto", "always", "never"], help="port cell display")
    render.add_argument("--no-edge-labels", action="store_true", help="hide tensor dtype/shape on edges")
    render.add_argument("--no-names", action="store_true", help="hide node names")
    render.add_argument("--no-attributes", action="store_true", help="hide operation attributes")
    render.add_argument("--no-clusters", action="store_true", help="ignore visual groups")
    render.add_argument("--max-text-length", type=int, default=48, help="truncate node text lines (0 = never)")
    render.add_argument("--format", dest="output_format", default=None, help="Graphviz output format (default: svg)")
    render.add_argument("--timeout", type=float, default=None, help="abort Graphviz after this many seconds")
    render.add_argument(
        "--large-graph-threshold",
        type=int,
        default=800,
        metavar="N",
        help="use cheaper Graphviz layout settings from N nodes on (0 = never, default: 800)",
    )
    render.add_argument("--dot-path", default=None, help="path to the Graphviz dot executable")
    render.add_argument(
        "--graph-attr",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra Graphviz graph attribute, e.g. splines=polyline (repeatable)",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="print only errors")
    return parser


def _split(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def describe_passes() -> str:
    lines = []
    for name, pass_cls in sorted(available_passes().items()):
        lines.append(f"{name}: {pass_cls.description}")
        for field in dataclasses.fields(pass_cls.Options):
            lines.append(f"    --{name}-{field.name.replace('_', '-')}  {_field_help(pass_cls, field)}")
    return "\n".join(lines)


def _cli_pass_options(args: argparse.Namespace) -> dict[str, dict[str, str]]:
    """Pass options given on the command line, grouped by pass name."""
    result: dict[str, dict[str, str]] = {}
    for pass_name, pass_cls in available_passes().items():
        for field in dataclasses.fields(pass_cls.Options):
            value = getattr(args, _option_dest(pass_name, field.name))
            if value is not None:
                result.setdefault(pass_name, {})[field.name] = value
    return result


def build_pipeline(args: argparse.Namespace) -> Pipeline:
    cli_options = _cli_pass_options(args)
    if args.config is not None:
        if args.passes:
            raise PassConfigError("Use either --passes or --config, not both")
        try:
            data = json.loads(args.config.read_text(encoding="utf-8"))
        except OSError as exc:
            raise PassConfigError(f"Cannot read config {args.config}: {exc.strerror}") from None
        except json.JSONDecodeError as exc:
            raise PassConfigError(f"Invalid JSON in {args.config}: {exc}") from None
        entries = data.get("passes") if isinstance(data, dict) else data
        if not isinstance(entries, list):
            raise PassConfigError(f"{args.config}: expected a list of passes or an object with a 'passes' list")
        # Command-line pass options override the ones in the file.
        merged = []
        for entry in entries:
            if isinstance(entry, dict) and entry.get("pass") in cli_options:
                entry = {**entry, "options": {**(entry.get("options") or {}), **cli_options[entry["pass"]]}}
            merged.append(entry)
        pipeline = Pipeline.from_config(merged)
        selected = [e.transformation.name for e in pipeline.entries]
    else:
        selected = _split(args.passes)
        pipeline = Pipeline()
        for name in selected:
            pass_cls = get_pass_class(name)
            pipeline.add(pass_cls(build_options(pass_cls, cli_options.get(name, {}))))

    unused = sorted(set(cli_options) - set(selected))
    if unused:
        flags = ", ".join(f"--{name}-*" for name in unused)
        raise PassConfigError(f"Options given for passes that are not selected ({flags}); add them to --passes")
    for name in _split(args.disable):
        pipeline.disable(name)
    return pipeline


def build_renderer(args: argparse.Namespace) -> GraphvizRenderer:
    graph_attributes = {}
    for item in args.graph_attr:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise PassConfigError(f"--graph-attr expects KEY=VALUE, got {item!r}")
        graph_attributes[key.strip()] = value.strip()
    output_format = args.output_format or (args.output.suffix.lstrip(".").lower() if args.output else "") or "svg"
    return GraphvizRenderer(
        GraphvizRenderOptions(
            rankdir=args.rankdir,
            ports=args.ports,
            edge_labels=not args.no_edge_labels,
            show_names=not args.no_names,
            show_attributes=not args.no_attributes,
            clusters=not args.no_clusters,
            max_text_length=args.max_text_length,
            output_format=output_format,
            timeout=args.timeout,
            dot_path=args.dot_path,
            graph_attributes=graph_attributes,
            large_graph_threshold=args.large_graph_threshold,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_passes:
        print(describe_passes())
        return 0
    if args.model is None:
        parser.error("--model is required")
    output = args.output or args.model.with_suffix(".svg").name
    args.output = Path(output)

    def info(message: str) -> None:
        if not args.quiet:
            print(message)

    try:
        pipeline = build_pipeline(args)
        renderer = build_renderer(args)
        result = visualize(
            args.model, args.output, pipeline, renderer=renderer, format_name=args.input_format, validate=args.validate
        )
        if args.dot_output is not None:
            # Re-render the final graph to DOT; cheap compared to the layout itself.
            args.dot_output.write_text(renderer.to_dot(result.graph), encoding="utf-8")
    except (ModelLoadError, PassConfigError, RenderError, GraphError) as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:  # invalid renderer options
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 1

    for transformation in pipeline.passes:
        if isinstance(transformation, HighlightNodesPass) and transformation.unmatched:
            print(f"{PROG}: warning: no node matched: {', '.join(transformation.unmatched)}", file=sys.stderr)

    t = result.timings
    info(f"Loaded {args.model}: {result.nodes_loaded} nodes, {result.edges_loaded} edges ({t.load_seconds:.3f} s)")
    for report in result.pass_reports:
        info(
            f"  pass {report.name}: {report.nodes_before} -> {report.nodes_after} nodes, "
            f"{report.edges_before} -> {report.edges_after} edges ({report.seconds:.3f} s)"
        )
    stats = renderer.stats
    info(
        f"Rendered {result.graph.num_nodes} nodes, {result.graph.num_edges} edges to {result.output_path} "
        f"({t.render_seconds:.3f} s: DOT generation {stats.source_seconds:.3f} s, Graphviz layout {stats.layout_seconds:.3f} s)"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
