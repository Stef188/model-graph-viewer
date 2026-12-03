"""Graphviz (dot) renderer producing SVG.

The DOT source is generated directly as text: every node is an HTML-like table whose
optional top/bottom rows hold input/output port cells, and every edge is attached to
those cells (``src:o<k>:s -> dst:i<k>:n``), so port numbers are visible and the edge
lands on the right port. The ``dot`` executable then lays out and writes the SVG.
"""

from __future__ import annotations

import colorsys
import hashlib
import html
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

from mgv.graph import Edge
from mgv.graph import Graph
from mgv.graph import Node
from mgv.render.base import GraphRenderer
from mgv.render.base import RenderError

#: Fill colors for common operation types; other types get a stable hashed pastel color.
FILL_COLOR_BY_TYPE: dict[str, str] = {
    "Parameter": "#EDEADE",
    "Result": "#EDEADE",
    "Input": "#EDEADE",
    "Output": "#EDEADE",
    "Constant": "#FFD54F",
    "MatMul": "#90CAF9",
    "Convolution": "#90CAF9",
    "GroupConvolution": "#90CAF9",
    "Add": "#B39DDB",
    "Multiply": "#B39DDB",
    "Subtract": "#B39DDB",
    "Divide": "#B39DDB",
    "Convert": "#E0E0E0",
    "Reshape": "#C5E1A5",
    "Transpose": "#C5E1A5",
    "Concat": "#C5E1A5",
    "Gather": "#C5E1A5",
    "Softmax": "#FFAB91",
    "ScaledDotProductAttention": "#FFAB91",
}
IO_FILL_COLOR = "#EDEADE"
DEFAULT_BORDER_COLOR = "#424242"
HIGHLIGHT_PENWIDTH = "3"

PORT_MODES = ("auto", "always", "never")

#: Cheaper dot settings for big graphs: fewer crossing-minimisation and network-simplex
#: iterations. On the 1 528-node simplified TinyLlama graph this cuts the layout from
#: minutes to ~15 s with a visually similar top-to-bottom layout (see README, Performance).
FAST_LAYOUT_ATTRIBUTES = {"mclimit": "0.1", "nslimit": "2", "nslimit1": "2"}


def color_for_type(op_type: str) -> str:
    """Fill color for an operation type; unknown types get a deterministic pastel."""
    known = FILL_COLOR_BY_TYPE.get(op_type)
    if known is not None:
        return known
    digest = hashlib.md5(op_type.encode("utf-8")).digest()
    hue = digest[0] / 255.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.85, 0.55)
    return f"#{int(r * 255):02X}{int(g * 255):02X}{int(b * 255):02X}"


def _truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(limit - 1, 1)] + "…"


def _h(text: str) -> str:
    """Escape text for a Graphviz HTML-like label."""
    return html.escape(text, quote=True)


def _q(text: str) -> str:
    """Quote text as a DOT string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def find_dot(explicit: str | None = None) -> str:
    """Locate the Graphviz ``dot`` executable (explicit path, $GRAPHVIZ_DOT, then PATH)."""
    for candidate in (explicit, os.environ.get("GRAPHVIZ_DOT")):
        if candidate:
            if Path(candidate).is_file():
                return candidate
            found = shutil.which(candidate)
            if found:
                return found
            raise RenderError(f"Graphviz executable not found: {candidate}")
    found = shutil.which("dot")
    if found is None:
        raise RenderError(
            "Graphviz 'dot' executable not found. Install Graphviz (https://graphviz.org/download/) "
            "and add its bin directory to PATH, or set GRAPHVIZ_DOT to the full path of dot."
        )
    return found


@dataclass
class GraphvizRenderOptions:
    #: Layout direction: TB (top to bottom), LR, BT or RL.
    rankdir: str = "TB"
    #: Show node names under the operation type.
    show_names: bool = True
    #: Show node ids.
    show_ids: bool = True
    #: Show operation attributes.
    show_attributes: bool = True
    #: Show tensor dtype/shape on edges.
    edge_labels: bool = True
    #: Port cells: "auto" (only where ambiguous), "always" or "never".
    ports: str = "auto"
    #: Max characters of a name/attribute line inside a node (full text is in the tooltip).
    max_text_length: int = 48
    #: Max attributes shown per node (the rest are summarised).
    max_attributes: int = 10
    #: Draw nodes with a visual group as Graphviz clusters.
    clusters: bool = True
    #: Output format passed to dot (-T), e.g. svg, png, pdf.
    output_format: str = "svg"
    #: Seconds before dot is killed (None = no limit).
    timeout: float | None = None
    #: Path to the dot executable (default: $GRAPHVIZ_DOT or PATH).
    dot_path: str | None = None
    #: Extra graph attributes, e.g. {"splines": "polyline"}.
    graph_attributes: dict[str, str] = field(default_factory=dict)
    #: From this many nodes on, FAST_LAYOUT_ATTRIBUTES are added (0 = never). Explicit
    #: graph_attributes always win.
    large_graph_threshold: int = 800


@dataclass
class RenderStats:
    source_seconds: float = 0.0
    layout_seconds: float = 0.0
    dot_bytes: int = 0


class GraphvizRenderer(GraphRenderer):
    """Renders a Graph with Graphviz ``dot`` using a top-to-bottom layered layout."""

    def __init__(self, options: GraphvizRenderOptions | None = None, **kwargs: object) -> None:
        if options is not None and kwargs:
            raise ValueError("Pass either options or keyword arguments, not both")
        self.options = options or GraphvizRenderOptions(**kwargs)  # type: ignore[arg-type]
        if self.options.ports not in PORT_MODES:
            raise ValueError(f"ports must be one of {', '.join(PORT_MODES)}; got {self.options.ports!r}")
        if self.options.rankdir.upper() not in {"TB", "LR", "BT", "RL"}:
            raise ValueError(f"rankdir must be TB, LR, BT or RL; got {self.options.rankdir!r}")
        self.stats = RenderStats()

    # ------------------------------------------------------------------ public
    def render(self, graph: Graph, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        start = time.perf_counter()
        source = self.to_dot(graph)
        self.stats = RenderStats(source_seconds=time.perf_counter() - start, dot_bytes=len(source.encode("utf-8")))

        dot = find_dot(self.options.dot_path)
        if output_path.parent and not output_path.parent.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)
        # The source goes through a temp file rather than stdin: large graphs produce
        # tens of MB of DOT text and this keeps memory flat and errors reproducible.
        with tempfile.TemporaryDirectory(prefix="mgv_") as tmp:
            dot_file = Path(tmp) / "graph.dot"
            dot_file.write_text(source, encoding="utf-8")
            cmd = [dot, f"-T{self.options.output_format}", str(dot_file), "-o", str(output_path)]
            start = time.perf_counter()
            try:
                completed = subprocess.run(cmd, capture_output=True, text=True, timeout=self.options.timeout)
            except subprocess.TimeoutExpired:
                raise RenderError(
                    f"Graphviz did not finish within {self.options.timeout} s; try simplifying the graph with "
                    "passes (e.g. hide-constants) or disable edge labels"
                ) from None
            self.stats.layout_seconds = time.perf_counter() - start
        if completed.returncode != 0:
            message = (completed.stderr or completed.stdout).strip()
            raise RenderError(f"Graphviz failed (exit code {completed.returncode}): {message}")
        return output_path

    def to_dot(self, graph: Graph) -> str:
        """DOT source for ``graph``."""
        opts = self.options
        lines: list[str] = [f"digraph {_q(graph.name or 'graph')} {{"]
        graph_attrs = {
            "rankdir": opts.rankdir.upper(),
            "ranksep": "0.3",
            "nodesep": "0.25",
            "fontname": "Helvetica",
        }
        if opts.large_graph_threshold and graph.num_nodes >= opts.large_graph_threshold:
            graph_attrs.update(FAST_LAYOUT_ATTRIBUTES)
        if opts.clusters and any(node.visual.group for node in graph.nodes):
            # Without global ranking dot ranks every cluster on its own, which can put
            # consecutive clusters (decoder layers) side by side instead of one after another.
            graph_attrs["newrank"] = "true"
        graph_attrs.update(opts.graph_attributes)
        lines.append("  graph [" + ", ".join(f"{k}={_q(str(v))}" for k, v in graph_attrs.items()) + "];")
        lines.append(
            '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, '
            f'margin="0.05,0.03", color="{DEFAULT_BORDER_COLOR}"];'
        )
        lines.append('  edge [fontname="Helvetica", fontsize=8, arrowsize=0.5, color="#546E7A", fontcolor="#37474F"];')

        # Visible port numbers per node, computed once from the edges: O(E).
        in_ports: defaultdict[int, set[int]] = defaultdict(set)
        out_ports: defaultdict[int, set[int]] = defaultdict(set)
        for edge in graph.edges:
            out_ports[edge.src].add(edge.src_port)
            in_ports[edge.dst].add(edge.dst_port)
        show_in = {nid: self._show_port_row(ports) for nid, ports in in_ports.items()}
        show_out = {nid: self._show_port_row(ports) for nid, ports in out_ports.items()}

        groups: defaultdict[str, list[Node]] = defaultdict(list)
        ungrouped: list[Node] = []
        for node in graph.nodes:
            if opts.clusters and node.visual.group:
                groups[node.visual.group].append(node)
            else:
                ungrouped.append(node)

        for node in ungrouped:
            lines.append("  " + self._node_statement(graph, node, in_ports, out_ports, show_in, show_out))
        for index, (group, members) in enumerate(groups.items()):
            lines.append(f"  subgraph cluster_{index} {{")
            lines.append(
                f'    label={_q(group)}; style="rounded,dashed"; color="#90A4AE"; fontsize=11; fontcolor="#455A64";'
            )
            for node in members:
                lines.append("    " + self._node_statement(graph, node, in_ports, out_ports, show_in, show_out))
            lines.append("  }")

        for edge in graph.edges:
            lines.append("  " + self._edge_statement(edge, show_in, show_out))
        lines.append("}")
        return "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- helpers
    def _show_port_row(self, ports: set[int]) -> bool:
        if self.options.ports == "always":
            return True
        if self.options.ports == "never":
            return False
        # auto: a single connection on port 0 is unambiguous; anything else is shown.
        return ports != {0}

    def _node_statement(
        self,
        graph: Graph,
        node: Node,
        in_ports: dict[int, set[int]],
        out_ports: dict[int, set[int]],
        show_in: dict[int, bool],
        show_out: dict[int, bool],
    ) -> str:
        opts = self.options
        rows: list[str] = []
        if show_in.get(node.node_id):
            rows.append(self._port_row(sorted(in_ports[node.node_id]), "i"))

        title = f"<B>{_h(node.op_type)}</B>"
        if opts.show_ids:
            title += f' <FONT POINT-SIZE="8" COLOR="#616161">#{node.node_id}</FONT>'
        rows.append(f"<TR><TD>{title}</TD></TR>")
        if opts.show_names and node.name and node.name != node.op_type:
            name = _h(_truncate(node.name, opts.max_text_length))
            rows.append(f'<TR><TD><FONT POINT-SIZE="8" COLOR="#424242">{name}</FONT></TD></TR>')
        if opts.show_attributes and node.attributes:
            items = list(node.attributes.items())
            shown = items if opts.max_attributes <= 0 else items[: opts.max_attributes]
            for key, value in shown:
                text = _h(_truncate(f"{key}: {value}", opts.max_text_length))
                rows.append(f'<TR><TD ALIGN="LEFT"><FONT POINT-SIZE="8">{text}</FONT></TD></TR>')
            if len(shown) < len(items):
                more = len(items) - len(shown)
                rows.append(f'<TR><TD ALIGN="LEFT"><FONT POINT-SIZE="8">… {more} more</FONT></TD></TR>')
        for extra in node.visual.extra_rows:
            # Rows from passes carry the information hidden from the drawing (dtype,
            # shape, shared marker); they may be twice as long as other lines.
            text = _h(_truncate(extra, 2 * opts.max_text_length))
            rows.append(f'<TR><TD ALIGN="LEFT"><FONT POINT-SIZE="9">{text}</FONT></TD></TR>')
        if show_out.get(node.node_id):
            rows.append(self._port_row(sorted(out_ports[node.node_id]), "o"))

        label = '<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="1">' + "".join(rows) + "</TABLE>>"
        attrs = {
            "label": label,
            "id": _q(f"node{node.node_id}"),
            "tooltip": _q(self._tooltip(node)),
        }
        if node.visual.fill_color:
            fill = node.visual.fill_color
        elif graph.is_input(node.node_id) or graph.is_output(node.node_id):
            fill = IO_FILL_COLOR
        else:
            fill = color_for_type(node.op_type)
        attrs["fillcolor"] = _q(fill)
        if node.visual.border_color:
            attrs["color"] = _q(node.visual.border_color)
            attrs["penwidth"] = HIGHLIGHT_PENWIDTH
        body = ", ".join(f"{key}={value}" for key, value in attrs.items())
        return f"n{node.node_id} [{body}];"

    @staticmethod
    def _port_row(ports: list[int], prefix: str) -> str:
        cells = "".join(
            f'<TD PORT="{prefix}{p}" BORDER="1" COLOR="#9E9E9E" BGCOLOR="#FFFFFF" CELLPADDING="1">'
            f'<FONT POINT-SIZE="7">{p}</FONT></TD>'
            for p in ports
        )
        return f'<TR><TD><TABLE BORDER="0" CELLSPACING="2" CELLPADDING="0"><TR>{cells}</TR></TABLE></TD></TR>'

    @staticmethod
    def _tooltip(node: Node) -> str:
        lines = [f"{node.op_type} #{node.node_id}", node.name]
        lines += [f"{k}: {v}" for k, v in node.attributes.items()]
        lines += node.visual.extra_rows
        return "\n".join(lines)

    def _edge_statement(self, edge: Edge, show_in: dict[int, bool], show_out: dict[int, bool]) -> str:
        # Compass points pin edges to the bottom/top of port cells in TB layouts only.
        tail_side, head_side = (":s", ":n") if self.options.rankdir.upper() == "TB" else ("", "")
        tail = f"n{edge.src}:o{edge.src_port}{tail_side}" if show_out.get(edge.src) else f"n{edge.src}"
        head = f"n{edge.dst}:i{edge.dst_port}{head_side}" if show_in.get(edge.dst) else f"n{edge.dst}"
        attrs = [
            f'id="edge{edge.edge_id}"',
            f"tooltip={_q(f'out {edge.src_port} -> in {edge.dst_port}: {edge.tensor}')}",
        ]
        if self.options.edge_labels:
            attrs.append(f"label={_q(' ' + str(edge.tensor))}")
        return f"{tail} -> {head} [{', '.join(attrs)}];"
