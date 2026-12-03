# Model Graph Viewer

A small, extensible Python library and command-line tool that turns neural network
computational graphs (OpenVINO IR) into readable SVG diagrams. A model is loaded into a
framework-independent graph, transformed by a configurable sequence of **passes** (hide
Constants, highlight nodes, fold weight decompression, collapse decoder layers, …) and
rendered with Graphviz `dot`.

```
model.xml ──► Loader ──► Graph ──► Pass 1 ─► Pass 2 ─► … ──► Renderer ──► graph.svg
            (OpenVINO)  (IR, no                              (Graphviz dot)
                         framework objects)
```

The two required passes on the graph from the assignment (`starter_code.py` rebuilt as an
OpenVINO model), and on a graph with edge cases:

| raw | `--passes hide-constants` | edge cases, `hide-constants,highlight` |
|---|---|---|
| <img src="examples/svg/toy/starter_raw.svg" width="220"> | <img src="examples/svg/toy/starter_hide_constants.svg" width="110"> | <img src="examples/svg/toy/edge_cases_hide_highlight.svg" width="290"> |
| Constants are separate nodes | `[1]: fp32[768, 1024]` on the MatMul, port kept | `(shared: 2)` on both consumers; both nodes named `dup` red |

TinyLlama-1.1B-Chat-v1.0: 3 168 nodes and 3 741 edges raw, 45 nodes after the custom
passes (top parts shown; click an image for the full SVG):

| raw decoder layer 0 (top part) | overview: `fold-constant-subgraphs, hide-constants, collapse-scopes, detach-high-fanout` |
|---|---|
| [<img src="docs/images/tinyllama_layer0_raw_top.png" width="420">](examples/svg/tinyllama/05_layer0_raw.svg) | [<img src="docs/images/tinyllama_overview_top.png" width="420">](examples/svg/tinyllama/04_overview.svg) |
| every weight is a Constant → Convert pair, every shape a Constant | inputs, RoPE, then one box per decoder layer (`layers.0` … `layers.21`), final norm, `lm_head` |

Contents: [Getting started](#getting-started) · [CLI](#command-line-interface) ·
[Python API](#python-api) · [Passes](#transformation-passes) ·
[Custom visualization improvements](#custom-visualization-improvements-tinyllama) ·
[Architecture](#architecture) · [Extensibility](#extensibility) · [Testing](#testing) ·
[Performance](#performance) · [Examples](#examples) · [Known limitations](#known-limitations-and-possible-improvements)

### Deliverables (assignment section 8)

| Deliverable | Where |
|---|---|
| 1. Source code: library, CLI, model parsing, intermediate graph, passes, SVG rendering | [`src/model_graph_viewer/`](src/model_graph_viewer) (library), [`model_graph_viewer.py`](model_graph_viewer.py) (CLI entry point) |
| 2. Unit and integration tests | [`tests/`](tests): graph, OpenVINO loader, passes, pipeline, custom passes, rendering, CLI end-to-end (96 tests) |
| 3. Model examples (≥ 3 OpenVINO models incl. TinyLlama) | TinyLlama-1.1B-Chat-v1.0 (fp16 and INT8), ResNet-18, all-MiniLM-L6-v2, plus small generated models: [Example models](#example-models-tinyllama-resnet-18-minilm) |
| 4. Generated SVG files, before and after | [`examples/svg/`](examples/svg), listed in [Examples](#examples) |
| 5. README: Getting started | [Getting started](#getting-started) |
| Usage examples (CLI and Python API, selecting and configuring passes) | [Command-line interface](#command-line-interface), [Python API](#python-api), [Transformation passes](#transformation-passes) |
| Architecture | [Architecture](#architecture) |
| Extensibility | [Extensibility](#extensibility): [new pass](#a-new-transformation-pass), [new model format](#a-new-model-format-eg-onnx) |
| Testing | [Testing](#testing) |
| Performance | [Performance](#performance) |
| Known limitations | [Known limitations and possible improvements](#known-limitations-and-possible-improvements) |
| Reproducibility | install and test: [Getting started](#getting-started); models: [`scripts/export_models.py`](scripts/export_models.py); all example SVGs: [`scripts/generate_examples.py`](scripts/generate_examples.py) |

---

## Getting started

Requirements: Python ≥ 3.10 and [Graphviz](https://graphviz.org/download/) (the `dot`
executable).

```bash
# 1. Graphviz
#    Linux: sudo apt install graphviz     macOS: brew install graphviz
#    Windows: winget install Graphviz.Graphviz  (or MSYS2: pacman -S mingw-w64-ucrt-x86_64-graphviz)
dot -V                       # must work, or set GRAPHVIZ_DOT=/full/path/to/dot

# 2. The package (editable) with test dependencies
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"      # or: pip install -r requirements.txt

# 3. First graph: small example models are generated locally
python examples/toy_models.py models/toy
python model_graph_viewer.py --model models/toy/edge_cases.xml --output edge_cases.svg
python model_graph_viewer.py --model models/toy/edge_cases.xml --output edge_cases_simple.svg \
    --passes hide-constants,highlight --highlight-names dup
```

Open the SVG in a browser. Hovering a node shows its full name, all attributes and hidden
inputs (SVG tooltips).

### Example models (TinyLlama, ResNet-18, MiniLM)

Large models are not committed. They are exported with a separate set of dependencies
(PyTorch + Optimum Intel), ideally in a separate virtual environment:

```bash
pip install -r requirements-export.txt
python scripts/export_models.py --output ../models            # all four models
python scripts/export_models.py --output ../models tinyllama  # or just one
```

| key | model | how |
|---|---|---|
| `tinyllama` | TinyLlama-1.1B-Chat-v1.0, fp16 weights (2.2 GB) | `optimum-cli export openvino --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --weight-format fp16` |
| `tinyllama-int8` | the same with INT8 weight compression (NNCF, via `--weight-format int8`) | optimum-cli |
| `resnet18` | torchvision ResNet-18 (random weights — only the structure matters) | `ov.convert_model` |
| `minilm` | sentence-transformers/all-MiniLM-L6-v2 (6-layer BERT encoder) | optimum-cli |

Then reproduce every SVG in [`examples/svg`](examples/svg) and its timings:

```bash
python scripts/generate_examples.py --models ../models
```

---

## Command-line interface

`python model_graph_viewer.py …` (or the installed `model-graph-viewer …` entry point):

```bash
# no transformation passes
model-graph-viewer --model model.xml --output graph.svg

# passes are applied in the given order
model-graph-viewer -m model.xml -o simple.svg --passes hide-constants,highlight \
    --highlight-names "MatMul_12,Add_3" --highlight-color blue

# regex highlighting, decompression folding, layer overview
model-graph-viewer -m openvino_model.xml -o overview.svg \
    --passes fold-constant-subgraphs,hide-constants,collapse-scopes,detach-high-fanout \
    --collapse-scopes-pattern "__module\.(?:model\.)?(layers\.\d+|norm|rotary_emb|embed_tokens)\b"

# a whole pipeline from a JSON file; individual passes can be disabled
model-graph-viewer -m openvino_model.xml -o layer0.svg --config configs/llm_layer0.json --disable highlight

model-graph-viewer --list-passes   # all passes and their options
model-graph-viewer --help
```

| option | meaning |
|---|---|
| `-m/--model PATH` | input model (OpenVINO IR `.xml`; the `.bin` next to it is used) |
| `-o/--output PATH` | output file; the extension selects the format (`.svg` default, `.png`, `.pdf` work too) |
| `-p/--passes a,b,c` | passes to apply, in this order (default: none) |
| `--<pass>-<option> VALUE` | pass options, generated from each pass's `Options` dataclass, e.g. `--highlight-names`, `--hide-constants-keep-for Reshape`, `--select-nodes-context 2`. Lists are comma-separated, booleans `true/false` |
| `--config FILE.json` | pipeline from a file (instead of `--passes`); command-line pass options override the file |
| `--disable a,b` | skip these passes (e.g. ones enabled in a config file) |
| `--validate` | check graph consistency after every pass |
| `--rankdir TB\|LR\|BT\|RL`, `--ports auto\|always\|never`, `--no-edge-labels`, `--no-names`, `--no-attributes`, `--no-clusters`, `--max-text-length N` | rendering |
| `--large-graph-threshold N` | from N nodes on (default 800) use cheaper `dot` settings (`mclimit=0.1, nslimit=2, nslimit1=2`); 0 disables; `--graph-attr` overrides |
| `--timeout S`, `--dot-path PATH`, `--graph-attr KEY=VALUE`, `--dot-output FILE.dot` | Graphviz control / debugging |

Config file format (see [`configs/`](configs)):

```json
{
  "passes": [
    {"pass": "fold-constant-subgraphs"},
    {"pass": "hide-constants", "options": {"keep_for": ["Reshape"]}},
    {"pass": "highlight", "enabled": false, "options": {"names": ["MatMul_1"]}}
  ]
}
```

Errors (missing or malformed model, missing `.bin`, unknown pass or option, bad option
value, Graphviz missing/failing/timing out) are reported as one line on stderr with exit
code 1; invalid command-line syntax exits with code 2. After a run the CLI prints the graph
size and the time of every stage:

```
Loaded openvino_model.xml: 3168 nodes, 3741 edges (0.582 s)
  pass fold-constant-subgraphs: 3168 -> 2402 nodes, 3741 -> 2954 edges (0.009 s)
  pass hide-constants: 2402 -> 1528 nodes, 2954 -> 2025 edges (0.004 s)
  pass collapse-scopes: 1528 -> 45 nodes, 2025 -> 177 edges (0.010 s)
  pass detach-high-fanout: 45 -> 45 nodes, 177 -> 47 edges (0.000 s)
Rendered 45 nodes, 47 edges to overview.svg (0.303 s: DOT generation 0.001 s, Graphviz layout 0.298 s)
```

---

## Python API

```python
from mgv import (
    FoldConstantSubgraphsPass, GraphvizRenderer, HideConstantsPass, HighlightNodesPass,
    Pipeline, load_graph, visualize,
)

# One call: load -> passes -> SVG, with timings
result = visualize(
    "openvino_model.xml",
    "simplified.svg",
    [FoldConstantSubgraphsPass(), HideConstantsPass(), HighlightNodesPass(names=["MatMul_12"])],
)
print(result.nodes_loaded, "->", result.graph.num_nodes, result.timings)

# Step by step
graph = load_graph("openvino_model.xml")          # or load_graph(ov_model) for an openvino.Model
pipeline = Pipeline([HideConstantsPass(), HighlightNodesPass(names=["a", "b"], color="blue")])
pipeline.disable("highlight")                      # enable/disable individual passes
graph = pipeline.run(graph, validate=True)
print([(r.name, r.seconds) for r in pipeline.reports])
GraphvizRenderer(rankdir="TB", edge_labels=True).render(graph, "graph.svg")

# The same pipeline from configuration data (what the CLI uses)
pipeline = Pipeline.from_config([
    {"pass": "hide-constants"},
    {"pass": "highlight", "options": {"names": "a,b"}},
])

# The graph itself
for node in graph.nodes:
    for edge in graph.in_edges(node.node_id):      # sorted by input port
        print(f"{graph.node(edge.src).name}:out{edge.src_port} -> {node.name}:in{edge.dst_port} {edge.tensor}")
```

Passes modify the graph **in place** and return it (no hidden copies of large graphs). Use
`graph.copy()` to keep the untransformed graph. The source model is never modified: the
loader only reads it, and the graph holds no references to OpenVINO objects.

---

## Transformation passes

| pass | what it does | options |
|---|---|---|
| `highlight` | Red border (visual metadata) on every node whose name matches; duplicate names are all highlighted; unmatched names are reported | `names`, `color=red`, `regex=false` (full match) |
| `hide-constants` | Removes `Constant → op` connections and adds `[port]: dtype[shape]` to the consumer, with `(shared: <constant id>)` when the Constant has more than one consumer; removes a Constant once it has no visible connection | `constant_types=Constant`, `keep_for` (consumer types that keep their Constant edges) |
| `fold-constant-subgraphs` | Folds constant-only chains (weight decompression `Constant(f16)→Convert`, NNCF's `Constant(u8)→Convert→Subtract→Multiply`) into one row: `[1]: u8→fp32[2048, 2048] (Convert→Subtract→Multiply→Convert)` | `op_types`, `constant_types`, `include_plain_constants` |
| `group-scopes` | Draws operations of the same module scope as a Graphviz cluster | `pattern`, `absorb`, `absorb_pattern` |
| `collapse-scopes` | Replaces each scope (e.g. decoder layer) by one summary node, keeping all external connections, ports and tensor metadata; guaranteed to keep the graph acyclic | `pattern`, `absorb`, `absorb_pattern`, `min_nodes`, `top_op_types` |
| `detach-high-fanout` | Replaces the edges of tensors read by many nodes (RoPE tables, masks) with text references `[2]: fp32[…] ← Sin #73:0` | `min_consumers=5`, `producer_types` |
| `select-nodes` | Keeps nodes whose names match a regex plus N hops of context (greyed out), e.g. a single decoder layer | `pattern`, `context=1` |

The two required passes in detail:

**Node highlighting.** Exact names are looked up through the graph's name index (O(number
of names)), so highlighting on a 100 k-node graph takes microseconds. Only
`node.visual.border_color` changes: structure, attributes and other nodes stay untouched.
The renderer maps it to a thick border (`stroke="red"` in the SVG).

**Constant hiding.** For every connection `Constant:out0 → consumer:in[k]` the consumer gets
the row `[k]: fp32[1024, 768]`. The port index is the *destination* input port, so it stays
unambiguous even after the edge disappears. A Constant that feeds two or more inputs (of
one or several nodes) is *shared*: every one of its rows gets `(shared: <constant node id>)`,
so all users of the same tensor can be found. Rows are sorted by port. A Constant is
removed only when none of its connections remains visible: with `keep_for: [Reshape]`, a
Constant feeding a `Reshape` and an `Add` keeps its edge to the `Reshape`, is still drawn,
and the `Add` gets a shared row. Unused Constants are left alone. Values are never read:
the loader does not copy them, and the pass uses only edge dtype/shape.

Ordering matters and is under the user's control. For example, `fold-constant-subgraphs`
must run before `hide-constants` (afterwards the Constants it traces are gone), and
`detach-high-fanout` before `select-nodes` keeps the context of a selection local.

---

## Custom visualization improvements (TinyLlama)

Exploring the TinyLlama IR (in Netron and with this tool) showed four problems. Each
custom pass addresses one of them:

1. **40 % of the nodes are Constants** (1 257 of 3 168). → `hide-constants`.
2. **Weight decompression subgraphs.** Every fp16 weight is `Constant(f16) → Convert(f32) →
   MatMul` (388 Converts). After hiding Constants these Converts stay behind as input-less
   boxes next to every MatMul. In INT8 models compressed by NNCF each weight is a five-node
   subgraph `Constant(u8) → Convert → Subtract(zero point) → Multiply(scale) → Convert`.
   → **`fold-constant-subgraphs`** shows the weight as one row
   `[1]: u8→fp32[2048, 2048] (Convert→Subtract→Multiply→Convert)`. It finds every node
   computed only from Constants in one topological sweep, so it generalises to other
   decompression schemes. After `fold + hide` the fp16 and INT8 models produce the *same*
   1 528-node graph: precision becomes a label instead of structure.
3. **22 identical decoder layers** (~56–70 operations each, plus KV-cache plumbing that
   OpenVINO names `ReadValue_75301`, `Gather_74824`, …) — the main flow is lost in
   repetition. → **`collapse-scopes`** turns each layer into one box summarising its
   contents (`ops: 66 (11 Multiply, 7 MatMul, 6 Add, …)`, number of hidden weights).
   **`group-scopes`** draws the same scopes as clusters when the detail is needed. Unscoped
   helper nodes are *absorbed* into a scope when all their consumers (or producers) are in
   it.
4. **Tensors read by every layer** (RoPE `cos`/`sin`, attention mask, `beam_idx`) produce
   dozens of long parallel edges across the drawing, which dominate it. →
   **`detach-high-fanout`** replaces them with references such as
   `[1]: fp32[?, 1, 64] ← rotary_emb #3172:0`, so the main chain is drawn as a chain and
   every connection stays traceable by node id.

Results (all SVGs in [`examples/svg`](examples/svg)):

| view | nodes / edges | file |
|---|---|---|
| raw | 3 168 / 3 741 | `tinyllama/01_raw.svg` |
| `hide-constants` only | 1 911 / 2 429 | `tinyllama/02_hide_constants.svg` |
| `fold-constant-subgraphs, hide-constants` | 1 528 / 2 025 | `tinyllama/03_fold_hide_constants.svg` |
| overview: `+ collapse-scopes, detach-high-fanout` | **45 / 47** | `tinyllama/04_overview.svg` |
| layer 0, raw (`select-nodes`) | 128 / 135 | `tinyllama/05_layer0_raw.svg` |
| layer 0, simplified, sub-modules clustered, projections and SDPA highlighted | 70 / 78 | `tinyllama/06_layer0_simplified.svg` |
| INT8 layer 0 raw → simplified | 169 → 70 nodes | `tinyllama-int8/05_…`, `06_…` |

Why this is easier to read: the overview fits on one screen and shows the architecture
(embedding → RoPE → 22 × decoder layer → RMSNorm → `lm_head`). The layer-0 view shows one
block at full detail, with RMSNorm, attention (q/k/v/o projections, RoPE, KV-cache concat
with `Assign`, SDPA) and the SwiGLU MLP as labelled clusters. Each weight is a single
`dtype[shape]` line instead of 2–5 nodes.

| layer 0, simplified (top part: RMSNorm cluster, q/k/v projections highlighted, RoPE) |
|---|
| [<img src="docs/images/tinyllama_layer0_simplified_top.png" width="800">](examples/svg/tinyllama/06_layer0_simplified.svg) |

---

## Architecture

```
src/mgv/
├── graph.py                  Graph, Node, Edge, TensorInfo, VisualMetadata   (no dependencies)
├── loaders/
│   ├── base.py               ModelLoader ABC, registry (by extension / format name), load_model()
│   └── openvino_loader.py    OpenVINO IR / openvino.Model → Graph  (the only OpenVINO import)
├── passes/
│   ├── base.py               TransformationPass ABC, registry, option parsing, Pipeline
│   ├── highlight.py          hide_constants.py      (required)
│   └── fold_constant_subgraphs.py  scopes.py  detach_fanout.py  select_nodes.py   (custom)
├── render/
│   ├── base.py               GraphRenderer ABC
│   └── graphviz_renderer.py  Graph → DOT text → dot → SVG
├── api.py                    load_graph(), visualize() with per-stage timings
└── cli.py                    argparse CLI built on api.py and the pass registry
```

Dependencies point one way: `loaders → graph ← passes`, `render → graph`, `api/cli → all`.
Passes and the renderer import nothing from loaders. The OpenVINO import is lazy, so the
graph, passes and renderer work and are tested without OpenVINO.

### Intermediate representation

* **Node**: integer `node_id` (unique, never reused, independent of the name), `name` (may
  repeat), `op_type`, `attributes: dict[str, str]` and `visual: VisualMetadata`
  (`border_color`, `fill_color`, `extra_rows`, `group`, `tags`). Visualization metadata is
  kept apart from operation attributes, so passes never fake model attributes.
* **Edge** (immutable): `src, src_port → dst, dst_port` plus `TensorInfo(dtype, shape)`. A
  shape is a tuple of `int` (static) or `str` (dynamic `"?"` or bounded `"1..512"`).
  `shape=None` means unknown rank and `dtype=None` an unknown type, so missing metadata is
  representable rather than guessed.
* **Graph**: a directed *multigraph* (several edges between the same pair: `Multiply(x, x)`,
  `Split.out0/out1 → Add`) stored as `dict[id, Node]` + `dict[id, Edge]`. Each node keeps
  the ids of its incoming and outgoing edges, plus indexes `name → ids` and
  `(dst, dst_port) → edge`. Lookups, insertion and removal are O(1) or O(degree), and
  `remove_node` removes incident edges, so the remaining graph is always consistent.
  Invariant: an input port has at most one producer (enforced). Model inputs and outputs
  are explicit (`graph.inputs` / `graph.outputs`). `validate()` checks all invariants (used
  by tests and `--validate`). `collapse()` replaces a node set by one node, re-creating
  every external connection with one port per distinct tensor.
* dicts are used as ordered sets, so iteration, ids and output are deterministic.

### Key design decisions and trade-offs

* **Passes mutate in place** and return the graph: no per-pass copy (memory requirement).
  The API is still `graph = pass.apply(graph)`, so a pass may also return a new graph.
  `Graph.copy()` is cheap (immutable edges are shared) for callers who need the original.
* **Option dataclasses** per pass give one source of truth for defaults, Python keyword
  arguments, JSON config validation and auto-generated CLI flags (`--highlight-names`).
* **Registries** (`@register_loader`, `@register_pass`) decouple discovery from use: a new
  pass or format is a new module, with no edits to the parser, renderer or CLI.
* **Renderer writes DOT text itself** (instead of the `graphviz` Python package):
  HTML-like labels with port cells and port-anchored edges (`n3:o1:s -> n9:i0:n`), full
  control over escaping, a timeout for `dot`, and no extra dependency. Graphviz `dot` is
  the layered (Sugiyama) layout recommended for data-flow graphs. Ports are drawn only
  where they carry information (`--ports auto`: a node whose only connection is port 0
  gets no port row; anything else shows the port numbers). Every edge also has a tooltip
  `out k -> in m: dtype[shape]`, and every node a tooltip with its full name and
  attributes.
* **Unknown operation types** are first-class: colours come from a small table for common
  types or a stable hash for anything else.
* **Scopes from names**: module structure is recovered from node names with a regex
  (configurable per model family) instead of being hard-coded for one exporter.
* **Collapsing never creates cycles**: `collapse-scopes` contracts all scopes at once and
  computes strongly connected components (iterative Tarjan, O(V + E)). Unscoped nodes in
  a component with a single scope are absorbed (the scope's convex hull). Scopes that
  would form a cycle with each other stay expanded and are reported in `pass.skipped`.

---

## Extensibility

### A new transformation pass

Create a module, register the class, done. The pass appears in `--list-passes`, gets
`--<name>-<option>` CLI flags and can be used in JSON configs.

```python
# src/mgv/passes/remove_converts.py   (and import it in src/mgv/passes/__init__.py,
#                                      or anywhere before use for an external plugin)
from dataclasses import dataclass, field
from mgv.graph import Graph
from mgv.passes.base import TransformationPass, register_pass

@dataclass
class BypassOptions:
    op_types: list[str] = field(default_factory=lambda: ["Convert"])

@register_pass
class BypassOpsPass(TransformationPass):
    """Removes single-input ops, connecting their producer directly to their consumers."""
    name = "bypass-ops"
    description = "Remove pass-through operations such as Convert."
    Options = BypassOptions

    def apply(self, graph: Graph) -> Graph:
        for node in [n for n in graph.nodes if n.op_type in self.options.op_types]:
            inputs = graph.in_edges(node.node_id)
            if len(inputs) != 1:
                continue
            source = inputs[0]
            consumers = graph.out_edges(node.node_id)
            graph.remove_node(node.node_id)
            for edge in consumers:
                graph.add_edge(source.src, source.src_port, edge.dst, edge.dst_port, edge.tensor)
        return graph
```

```bash
model-graph-viewer -m model.xml -o out.svg --passes bypass-ops --bypass-ops-op-types Convert,ConvertLike
```

### A new model format (e.g. ONNX)

Implement `ModelLoader.load()` to build a `Graph`, and register it. Passes and the renderer
need no change: they only see `Graph`. The `Constant`-based passes accept other constant
type names (`--hide-constants-constant-types Initializer`).

```python
# src/mgv/loaders/onnx_loader.py   (+ import in src/mgv/loaders/__init__.py)
import onnx
from mgv.graph import Graph, TensorInfo
from mgv.loaders.base import ModelLoader, register_loader

@register_loader
class ONNXLoader(ModelLoader):
    format_name = "onnx"
    extensions = (".onnx",)

    def load(self, model) -> Graph:
        proto = onnx.load(str(model), load_external_data=False).graph
        graph = Graph(proto.name)
        producer = {}                                  # tensor name -> (node id, output port)
        for init in proto.initializer:                 # weights become Constant nodes
            node = graph.add_node(init.name, "Constant")
            producer[init.name] = (node.node_id, 0)
        for value in proto.input:
            if value.name not in producer:
                node = graph.add_node(value.name, "Parameter")
                graph.mark_input(node.node_id)
                producer[value.name] = (node.node_id, 0)
        for op in proto.node:                          # ONNX nodes are topologically sorted
            node = graph.add_node(op.name or op.op_type, op.op_type)
            for port, name in enumerate(op.input):
                if name in producer:
                    src, src_port = producer[name]
                    graph.add_edge(src, src_port, node.node_id, port, TensorInfo())  # + value_info dtype/shape
            for port, name in enumerate(op.output):
                producer[name] = (node.node_id, port)
        # ... Result nodes for proto.output, attributes, tensor metadata from value_info
        return graph
```

A different renderer (e.g. an interactive HTML/JS view) implements
`GraphRenderer.render(graph, path)` and reads the same `node.visual` metadata.

---

## Testing

```bash
pytest            # 96 tests, ~5 s; rendering tests are skipped if Graphviz is not installed
pytest -v tests/test_passes.py
pytest --cov=mgv  # line coverage: 95 % overall, 95–100 % for every pass (needs pytest-cov)
```

| file | covers |
|---|---|
| `tests/test_graph.py` | node/edge creation, unique ids vs duplicate names, port-to-port connectivity (the Split/MatMul/Add example), multiple edges between the same nodes, one producer per input port, dynamic/bounded/unknown shapes, missing metadata, node removal keeps consistency, copy independence, topological order and cycle detection, `collapse` port mapping |
| `tests/test_openvino_loader.py` | OpenVINO models built with `openvino.opset13` and saved as IR: op types, port indices (`Split.out1 → Add.in0`), shared Constants, duplicate names, `?` and `1..16` dimensions, multiple inputs/outputs, no tensor values copied, model object and files unchanged, errors for missing/invalid/unsupported files and missing `.bin` |
| `tests/test_passes.py` | highlight: only matching nodes change, duplicates, regex, unmatched names, bad options. hide-constants: single and shared Constants (marker with id), same Constant on two ports, port order, unrelated connections preserved, Constant kept while a visible edge remains, idempotence |
| `tests/test_pipeline.py` | execution order, enable/disable, order-dependent results, validity after several passes, per-pass reports, config parsing and errors, string option conversion, registering a new pass without touching other components |
| `tests/test_custom_passes.py` | fp16/int8 decompression folding, scopes and absorption, collapse keeps connections and highlights, convex hull absorption, two scopes that would form a cycle stay expanded, SCC algorithm on deep graphs, fan-out detaching, node selection |
| `tests/test_render.py` | DOT content (ports, labels, escaping, unknown types, clusters, options); SVG is well-formed XML, contains every node/edge id, highlighted node has `stroke="red"`, others do not; Graphviz errors and missing `dot` |
| `tests/test_cli_e2e.py` | **end-to-end**: OpenVINO IR → passes → SVG via the Python API, the CLI and the `model_graph_viewer.py` script; config files, `--disable`, option overrides, error messages and exit codes |

Code style: `ruff check .` and `mypy src/mgv` are clean.

Graph transformations are tested on small synthetic graphs (independent of parsing and
rendering). The OpenVINO tests build their models in code, so no downloads are needed.

---

## Performance

Measured with `python scripts/benchmark.py --layers 100 160 1000 4000 --repeat 3` (results in [`benchmarks/results.json`](benchmarks/results.json)). Machine: AMD Ryzen AI 7 350 w/ Radeon 860M, 31.1 GB RAM, Windows 11, Python 3.13.13, OpenVINO 2026.5.0, Graphviz 14.1.5. Graph-side timings are the best of 3 runs; Graphviz layout is a single run.

### Real models

| model | nodes / edges | load IR | passes (total) | after passes | DOT text | layout raw | layout simplified |
|---|---|---|---|---|---|---|---|
| TinyLlama-1.1B-Chat-v1.0 (fp16) | 3,168 / 3,741 | 169.9 ms | 31.4 ms | 45 / 47 | 39.3 ms | 117 s | 0.36 s |
| TinyLlama-1.1B-Chat-v1.0 (int8) | 3,921 / 4,494 | 297.7 ms | 35.4 ms | 45 / 47 | 50.6 ms | 89 s | 0.36 s |
| ResNet-18 | 98 / 105 | 11.4 ms | 0.4 ms | 52 / 59 | 1.3 ms | 0.38 s | 0.37 s |
| all-MiniLM-L6-v2 | 444 / 489 | 35.8 ms | 2.0 ms | 239 / 278 | 5.5 ms | 0.53 s | 0.51 s |

Per-pass times on TinyLlama fp16 (overview pipeline): `fold-constant-subgraphs` 12.0 ms, `hide-constants` 5.4 ms, `collapse-scopes` 13.6 ms, `detach-high-fanout` 0.4 ms, `highlight` < 0.1 ms.
TinyLlama: overview pipeline (fold, hide, collapse-scopes, detach-high-fanout, highlight). ResNet-18 and MiniLM: fold + hide + highlight. "layout" is the `dot` subprocess producing SVG; "raw" is the unmodified graph.

### Scalability (synthetic transformer-like graphs)

`benchmark.py` builds graphs with the same structure as a decoder (`layers.N.*` names, weights with fp16 decompression, residual connections, shared inputs), so sizes can go well beyond the real models.

| nodes / edges | build | copy | topo. order | hide-constants | fold + hide | group-scopes | overview pipeline | DOT text | graph memory |
|---|---|---|---|---|---|---|---|---|---|
| 3,104 / 3,501 | 13.1 ms | 9.0 ms | 2.3 ms | 6.1 ms | 15.8 ms | 2.0 ms | 27.9 ms → 103 nodes | 36.2 ms | 4.9 MB |
| 4,964 / 5,601 | 22.8 ms | 14.6 ms | 4.0 ms | 10.1 ms | 27.9 ms | 4.4 ms | 51.6 ms → 163 nodes | 55.1 ms | 7.8 MB |
| 31,004 / 35,001 | 248.3 ms | 93.0 ms | 29.5 ms | 69.5 ms | 205.1 ms | 24.0 ms | 344.5 ms → 1,003 nodes | 335.0 ms | 48.6 MB |
| 124,004 / 140,001 | 1.47 s | 767.5 ms | 124.5 ms | 275.3 ms | 836.1 ms | 95.5 ms | 1.37 s → 4,003 nodes | 1.31 s | 194.5 MB |

### Where the time goes

* **Everything before Graphviz is linear and cheap.** Loading, all passes and DOT
  generation take well under 0.5 s on every real model. On the synthetic graphs the cost
  grows roughly linearly: 40× more nodes (3.1 k → 124 k) costs about 50× more time for
  every stage. At 124 k nodes / 140 k edges the complete overview pipeline takes 1.4 s and
  the graph uses about 195 MB (≈ 1.6 kB per node with its edges, attributes and indexes).
  `fold + hide` adds 16 MB of peak memory on top of that.
* **Graphviz layout is the bottleneck.** `dot` is single-threaded and its crossing
  minimisation and network-simplex ranking grow super-linearly. Graphs up to about 500
  nodes lay out in under a second; the raw TinyLlama graph (3 k nodes) takes about 1.5–2
  minutes, even with the cheaper settings below. That is about 3 000 times more than all
  the graph processing before it. Simplifying first is the real fix: the 45-node overview
  lays out in 0.36 s.
* **Cheaper `dot` settings for large graphs.** From 800 nodes upwards (configurable with
  `--large-graph-threshold`; `0` disables it), the renderer adds `mclimit=0.1 nslimit=2
  nslimit1=2`. Measured on TinyLlama after fold + hide (1 528 nodes / 2 025 edges, no edge
  labels):

  | `dot` settings | layout time |
  |---|---|
  | Graphviz defaults | did not finish in 30 min (timeout) |
  | `splines=line` only | did not finish in 30 min (timeout) |
  | `remincross=false mclimit=0.1` | did not finish in 30 min (timeout) |
  | `mclimit=0.1 nslimit=2 nslimit1=2` (used automatically) | 15 s |
  | same + `splines=line` | 10 s (straight edges, harder to read) |

  With the default settings the raw TinyLlama graph had not finished after 55 minutes
  (stopped). The cheaper settings produce a few more edge crossings, which matters little
  at this size. Every attribute can be overridden with `--graph-attr KEY=VALUE`.
* **Clusters cost layout time.** `group-scopes` clusters need `newrank=true`, otherwise
  `dot` places the 22 layer clusters side by side. With clusters, the fold + hide
  TinyLlama graph takes about 90 s instead of 13 s, so clusters are best used on a single
  block (`select-nodes`) or on the overview.
* **Two optimisations found by benchmarking.** (1) `collapse-scopes` originally computed a
  convex hull per scope (quadratic overall: 148 s at 124 k nodes). It now plans all scopes
  together with one quotient graph and Tarjan's SCC algorithm, which is O(V + E) per
  round: 1.5 s. (2) `Graph.copy()` used `copy.deepcopy` (8.3 s at 124 k nodes). It now
  shares the immutable `Edge`/`TensorInfo` objects and copies only the containers: 0.6–0.8 s.

---

## Examples

All generated by `python scripts/generate_examples.py` (the exact pass pipelines are in
that script; sizes and timings in `examples/svg/examples.json`).

| model | before | after |
|---|---|---|
| starter graph (the figure from the assignment) | [`toy/starter_raw.svg`](examples/svg/toy/starter_raw.svg) | [`toy/starter_hide_constants.svg`](examples/svg/toy/starter_hide_constants.svg) — `[1]: fp32[768, 1024]` on the MatMul |
| edge cases: Split with 2 outputs, shared Constant, duplicate names (`dup`), `Multiply(x, x)`, dynamic `?` and bounded `1..16` dims, 2 inputs/outputs | [`toy/edge_cases_raw.svg`](examples/svg/toy/edge_cases_raw.svg) | [`toy/edge_cases_hide_highlight.svg`](examples/svg/toy/edge_cases_hide_highlight.svg) — `(shared: 2)` on both MatMuls, both `dup` nodes red |
| fp16 weight decompression | [`toy/fp16_weights_raw.svg`](examples/svg/toy/fp16_weights_raw.svg) | [`toy/fp16_weights_fold.svg`](examples/svg/toy/fp16_weights_fold.svg) |
| **TinyLlama-1.1B-Chat-v1.0** (fp16) | [`01_raw.svg`](examples/svg/tinyllama/01_raw.svg) (3 168 nodes) | [`02_hide_constants.svg`](examples/svg/tinyllama/02_hide_constants.svg) → [`03_fold_hide_constants.svg`](examples/svg/tinyllama/03_fold_hide_constants.svg) → [`04_overview.svg`](examples/svg/tinyllama/04_overview.svg) |
| TinyLlama decoder layer 0 | [`05_layer0_raw.svg`](examples/svg/tinyllama/05_layer0_raw.svg) | [`06_layer0_simplified.svg`](examples/svg/tinyllama/06_layer0_simplified.svg) (clusters + highlighted projections/SDPA) |
| TinyLlama, INT8 weights (NNCF) | [`05_layer0_raw.svg`](examples/svg/tinyllama-int8/05_layer0_raw.svg) | [`06_layer0_simplified.svg`](examples/svg/tinyllama-int8/06_layer0_simplified.svg), [`04_overview.svg`](examples/svg/tinyllama-int8/04_overview.svg) |
| **ResNet-18** | [`01_raw.svg`](examples/svg/resnet18/01_raw.svg) (98 nodes) | [`02_fold_hide_constants.svg`](examples/svg/resnet18/02_fold_hide_constants.svg) (52), [`03_blocks.svg`](examples/svg/resnet18/03_blocks.svg) (one box per BasicBlock, `layer3.0` highlighted) |
| **all-MiniLM-L6-v2** (BERT) | [`01_raw.svg`](examples/svg/minilm/01_raw.svg) (444 nodes) | [`02_hide_constants.svg`](examples/svg/minilm/02_hide_constants.svg) (239), [`03_grouped_layers.svg`](examples/svg/minilm/03_grouped_layers.svg) (encoder layers as clusters), [`04_overview.svg`](examples/svg/minilm/04_overview.svg) |

---

## Known limitations and possible improvements

* **Graphviz layout dominates for large graphs.** `dot` is single-threaded and its
  crossing minimisation grows super-linearly. Graphs of a few hundred nodes take under a
  second, the full 1.5–3 k-node TinyLlama graphs take minutes (see [Performance](#performance)),
  and the resulting SVGs are huge and hard to navigate. The intended workflow is
  therefore to *simplify first* (overview, `select-nodes` for one block). Large graphs
  already get cheaper `dot` settings automatically. Possible improvements: the `sfdp`/ELK layouts, or an interactive web renderer (e.g. ELK.js or
  Cytoscape) with expand/collapse of scopes instead of static SVG.
* **Scopes come from node names.** `group-scopes`/`collapse-scopes` need a regex that
  matches the exporter's naming (defaults fit Hugging Face/optimum and torchvision
  exports). Names created by OpenVINO transformations (`Multiply_5567` for a fused
  Convolution in ResNet) carry no scope and are only handled by absorption. A structural
  alternative would detect repeated blocks by subgraph isomorphism/hashing.
* `collapse-scopes` leaves scopes expanded when collapsing them would create a cycle
  (reported in `pass.skipped`); it does not try to split such scopes.
* Port numbers of a collapsed node are its own (one per distinct external tensor). The
  mapping to the inner ports is not displayed.
* Subgraph-carrying operations (`If`, `Loop`, `TensorIterator`) are shown as single nodes;
  their bodies are not expanded.
* Tensor metadata lives on edges, so an output port without consumers (e.g. an unused
  `Split` output) is neither drawn nor stored. Storing per-port output metadata on nodes
  would fix this.
* Only OpenVINO IR is implemented; ONNX/PyTorch loaders would follow the documented
  `ModelLoader` interface (sketch above).
* The fold pass shows the dtype of the Constant on input port 0 of each chain (the weight),
  not of the zero point/scale.
* Very long names and attribute values are truncated in labels (`--max-text-length`). The
  full text is in the SVG tooltip.
