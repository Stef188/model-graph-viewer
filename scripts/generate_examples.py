"""Regenerate the example SVGs in examples/svg (and the timing table they come with).

    python scripts/generate_examples.py --models ../models          # all examples
    python scripts/generate_examples.py --only tinyllama --timeout 600

Every example is one CLI-equivalent API call: model + pass pipeline + render options.
Model files are expected as produced by scripts/export_models.py; the toy models are
created on the fly. Results (sizes and stage timings) are written to
examples/svg/examples.json and printed as a Markdown table.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from mgv import GraphvizRenderer  # noqa: E402
from mgv import GraphvizRenderOptions  # noqa: E402
from mgv import Pipeline  # noqa: E402
from mgv import RenderError  # noqa: E402
from mgv import visualize  # noqa: E402

# Scope regex for HF decoder models exported by optimum: decoder layers, the final norm,
# the rotary embedding and the embedding table each become one box.
LLM_SCOPES = r"__module\.(?:model\.)?(layers\.\d+|norm|rotary_emb|embed_tokens)\b"
LLM_OVERVIEW = [
    {"pass": "fold-constant-subgraphs"},
    {"pass": "hide-constants"},
    {"pass": "collapse-scopes", "options": {"pattern": LLM_SCOPES}},
    {"pass": "detach-high-fanout", "options": {"min_consumers": 5}},
]
LAYER0 = r"\.layers\.0\."
LAYER0_SUBMODULES = r"layers\.0\.(self_attn|mlp|input_layernorm|post_attention_layernorm)"
# "Before" view of layer 0: nothing simplified; only edges of tensors read by >= 5 nodes are
# detached so that the 1-hop context stays inside the layer.
LAYER0_RAW = [
    {"pass": "detach-high-fanout", "options": {"min_consumers": 5}},
    {"pass": "select-nodes", "options": {"pattern": LAYER0, "context": 1}},
]
# Tensors used by every layer (RoPE tables, mask) are detached first; otherwise one hop
# of context around layer 0 would pull in their consumers from all 22 layers.
LAYER0_DETAIL = [
    {"pass": "fold-constant-subgraphs"},
    {"pass": "hide-constants"},
    {"pass": "detach-high-fanout", "options": {"min_consumers": 5}},
    {"pass": "select-nodes", "options": {"pattern": LAYER0, "context": 1}},
    {"pass": "group-scopes", "options": {"pattern": LAYER0_SUBMODULES}},
    {"pass": "highlight", "options": {"names": [r".*ScaledDotProductAttention.*", r".*_proj/.*MatMul"], "regex": True}},
]


@dataclass
class Example:
    model: str  # key in MODEL_PATHS
    output: str  # path relative to examples/svg
    passes: list[dict[str, Any]] = field(default_factory=list)
    render: dict[str, Any] = field(default_factory=dict)
    description: str = ""


EXAMPLES: list[Example] = [
    # --- toy models (the figures of the assignment) ---------------------------------
    Example("starter", "toy/starter_raw.svg", description="starter_code.py graph as an OpenVINO model"),
    Example("starter", "toy/starter_hide_constants.svg", [{"pass": "hide-constants"}], description="Constant hiding"),
    Example(
        "edge_cases",
        "toy/edge_cases_raw.svg",
        description="Split ports, shared Constant, duplicate names, dynamic dims",
    ),
    Example(
        "edge_cases",
        "toy/edge_cases_hide_highlight.svg",
        [{"pass": "hide-constants"}, {"pass": "highlight", "options": {"names": ["dup"]}}],
        description="shared marker + both nodes named 'dup' highlighted",
    ),
    Example("fp16_weights", "toy/fp16_weights_raw.svg"),
    Example(
        "fp16_weights",
        "toy/fp16_weights_fold.svg",
        [{"pass": "fold-constant-subgraphs"}, {"pass": "hide-constants"}],
        description="Constant->Convert folded into the MatMul",
    ),
    # --- TinyLlama-1.1B-Chat-v1.0, fp16 weights ---------------------------------------
    Example("tinyllama", "tinyllama/01_raw.svg", render={"edge_labels": False}, description="full graph, no passes"),
    Example(
        "tinyllama",
        "tinyllama/02_hide_constants.svg",
        [{"pass": "hide-constants"}],
        render={"edge_labels": False},
        description="required pass only: Convert nodes of fp16 weights stay behind",
    ),
    Example(
        "tinyllama",
        "tinyllama/03_fold_hide_constants.svg",
        [{"pass": "fold-constant-subgraphs"}, {"pass": "hide-constants"}],
        render={"edge_labels": False},
        description="weight decompression folded as well",
    ),
    Example(
        "tinyllama",
        "tinyllama/04_overview.svg",
        LLM_OVERVIEW,
        description="custom passes: one box per decoder layer, shared tensors detached",
    ),
    Example(
        "tinyllama",
        "tinyllama/05_layer0_raw.svg",
        LAYER0_RAW,
        description="decoder layer 0 (+1 hop of context) without simplification",
    ),
    Example(
        "tinyllama",
        "tinyllama/06_layer0_simplified.svg",
        LAYER0_DETAIL,
        description="layer 0: constants folded, sub-modules clustered, projections and SDPA highlighted",
    ),
    # --- TinyLlama, INT8 weights (NNCF weight compression via optimum) ----------------
    Example(
        "tinyllama-int8",
        "tinyllama-int8/05_layer0_raw.svg",
        LAYER0_RAW,
        description="u8 weights with Convert/Subtract/Multiply decompression",
    ),
    Example(
        "tinyllama-int8",
        "tinyllama-int8/06_layer0_simplified.svg",
        LAYER0_DETAIL,
        description="decompression chains folded into '[1]: u8→fp32[...]' rows",
    ),
    Example("tinyllama-int8", "tinyllama-int8/04_overview.svg", LLM_OVERVIEW),
    # --- ResNet-18 ------------------------------------------------------------------------
    Example("resnet18", "resnet18/01_raw.svg"),
    Example(
        "resnet18",
        "resnet18/02_fold_hide_constants.svg",
        [{"pass": "fold-constant-subgraphs"}, {"pass": "hide-constants"}],
    ),
    Example(
        "resnet18",
        "resnet18/03_blocks.svg",
        [
            {"pass": "fold-constant-subgraphs"},
            {"pass": "hide-constants"},
            {"pass": "collapse-scopes", "options": {"pattern": r"__module\.(layer\d\.\d)\b"}},
            {"pass": "highlight", "options": {"names": ["layer3.0"]}},
        ],
        description="one box per BasicBlock, layer3.0 highlighted",
    ),
    # --- all-MiniLM-L6-v2 (BERT encoder) --------------------------------------------------
    Example("minilm", "minilm/01_raw.svg", render={"edge_labels": False}),
    Example(
        "minilm",
        "minilm/02_hide_constants.svg",
        [{"pass": "fold-constant-subgraphs"}, {"pass": "hide-constants"}],
    ),
    Example(
        "minilm",
        "minilm/03_grouped_layers.svg",
        [
            {"pass": "fold-constant-subgraphs"},
            {"pass": "hide-constants"},
            {"pass": "group-scopes", "options": {"pattern": r"encoder\.layer\.\d+"}},
        ],
        description="each encoder layer drawn as a cluster",
    ),
    Example(
        "minilm",
        "minilm/04_overview.svg",
        [
            {"pass": "fold-constant-subgraphs"},
            {"pass": "hide-constants"},
            {"pass": "collapse-scopes", "options": {"pattern": r"__module\.(embeddings|encoder\.layer\.\d+)\b"}},
            {"pass": "detach-high-fanout", "options": {"min_consumers": 4}},
        ],
    ),
]


def model_paths(models_dir: Path, toy_dir: Path) -> dict[str, Path]:
    return {
        "starter": toy_dir / "starter.xml",
        "edge_cases": toy_dir / "edge_cases.xml",
        "fp16_weights": toy_dir / "fp16_weights.xml",
        "tinyllama": models_dir / "tinyllama" / "openvino_model.xml",
        "tinyllama-int8": models_dir / "tinyllama-int8" / "openvino_model.xml",
        "resnet18": models_dir / "resnet18" / "resnet18.xml",
        "minilm": models_dir / "minilm" / "openvino_model.xml",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=ROOT.parent / "models", help="exported models directory")
    parser.add_argument("--output", type=Path, default=ROOT / "examples" / "svg")
    parser.add_argument("--only", nargs="*", help="model keys to (re)generate")
    parser.add_argument("--skip", nargs="*", default=[], help="output paths to skip")
    parser.add_argument("--timeout", type=float, default=1800, help="Graphviz timeout per example (s)")
    args = parser.parse_args()

    import toy_models

    toy_dir = args.output.parent / "models"
    toy_models.save_all(toy_dir)
    paths = model_paths(args.models, toy_dir)

    manifest_path = args.output / "examples.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for example in EXAMPLES:
        if (args.only and example.model not in args.only) or example.output in args.skip:
            continue
        model = paths[example.model]
        if not model.exists():
            print(f"skip {example.output}: {model} not found (run scripts/export_models.py)")
            continue
        out = args.output / example.output
        renderer = GraphvizRenderer(GraphvizRenderOptions(timeout=args.timeout, **example.render))
        try:
            result = visualize(model, out, Pipeline.from_config(example.passes), renderer=renderer)
        except RenderError as exc:
            print(f"FAILED {example.output}: {exc}")
            manifest[example.output] = {"model": example.model, "error": str(exc), "passes": example.passes}
            continue
        t = result.timings
        manifest[example.output] = {
            "model": example.model,
            "description": example.description,
            "passes": example.passes,
            "render": example.render,
            "nodes_loaded": result.nodes_loaded,
            "edges_loaded": result.edges_loaded,
            "nodes_rendered": result.graph.num_nodes,
            "edges_rendered": result.graph.num_edges,
            "load_s": round(t.load_seconds, 3),
            "transform_s": round(t.transform_seconds, 3),
            "dot_source_s": round(renderer.stats.source_seconds, 3),
            "layout_s": round(renderer.stats.layout_seconds, 3),
            "svg_bytes": out.stat().st_size,
        }
        print(
            f"{example.output}: {result.nodes_loaded}->{result.graph.num_nodes} nodes, "
            f"{result.edges_loaded}->{result.graph.num_edges} edges, load {t.load_seconds:.2f}s, "
            f"passes {t.transform_seconds:.3f}s, render {t.render_seconds:.2f}s"
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n| example | nodes | edges | load s | passes s | render s |\n|---|---|---|---|---|---|")
    for name, row in manifest.items():
        if "error" in row:
            print(f"| {name} | | | | | {row['error'][:60]} |")
            continue
        render_s = row["dot_source_s"] + row["layout_s"]
        print(
            f"| {name} | {row['nodes_loaded']} → {row['nodes_rendered']} | {row['edges_loaded']} → "
            f"{row['edges_rendered']} | {row['load_s']} | {row['transform_s']} | {render_s:.2f} |"
        )


if __name__ == "__main__":
    main()
