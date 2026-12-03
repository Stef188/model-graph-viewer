"""Benchmark the pipeline stages.

Part 1 (real models): model loading + graph construction, every pass, DOT generation and
Graphviz layout, for the exported example models.
Part 2 (synthetic graphs): graph processing only (construction, passes, DOT text) on
transformer-like graphs from ~5k up to ~200k nodes, to show how the library itself scales
independently of Graphviz.

    python scripts/benchmark.py --models ../models --layout-timeout 900 --output benchmarks/results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgv import Graph  # noqa: E402
from mgv import GraphvizRenderer  # noqa: E402
from mgv import GraphvizRenderOptions  # noqa: E402
from mgv import Pipeline  # noqa: E402
from mgv import RenderError  # noqa: E402
from mgv import TensorInfo  # noqa: E402
from mgv import load_model  # noqa: E402
from mgv.render import find_dot  # noqa: E402

SIMPLIFY = [{"pass": "fold-constant-subgraphs"}, {"pass": "hide-constants"}]
OVERVIEW = [
    *SIMPLIFY,
    {
        "pass": "collapse-scopes",
        "options": {"pattern": r"__module\.(?:model\.)?(layers\.\d+|norm|rotary_emb|embed_tokens)\b"},
    },
    {"pass": "detach-high-fanout"},
]
HIGHLIGHT = [{"pass": "highlight", "options": {"names": [r".*q_proj.*"], "regex": True}}]

REAL_MODELS = {
    "TinyLlama-1.1B-Chat-v1.0 (fp16)": ("tinyllama/openvino_model.xml", OVERVIEW),
    "TinyLlama-1.1B-Chat-v1.0 (int8)": ("tinyllama-int8/openvino_model.xml", OVERVIEW),
    "ResNet-18": ("resnet18/resnet18.xml", SIMPLIFY),
    "all-MiniLM-L6-v2": ("minilm/openvino_model.xml", SIMPLIFY),
}


def environment() -> dict[str, str]:
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    try:
        import openvino

        info["openvino"] = openvino.__version__
    except ImportError:
        pass
    try:
        out = subprocess.run([find_dot(), "-V"], capture_output=True, text=True, check=False)
        info["graphviz"] = (out.stderr or out.stdout).strip()
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            cpu = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                ],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.split("\n")
            info["cpu"] = cpu[0].strip()
            info["ram_gb"] = f"{int(cpu[1].strip()) / 2**30:.1f}"
        except Exception:
            pass
    return info


def timed(fn, repeat: int = 1) -> tuple[Any, float]:
    """Run fn ``repeat`` times; return the last result and the median time."""
    times = []
    result = None
    for _ in range(repeat):
        gc.collect()
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return result, statistics.median(times)


# ------------------------------------------------------------------ real models
def bench_real(models_dir: Path, layout_timeout: float, out_dir: Path, repeat: int) -> list[dict[str, Any]]:
    rows = []
    for label, (relative, passes) in REAL_MODELS.items():
        path = models_dir / relative
        if not path.exists():
            print(f"skip {label}: {path} missing")
            continue
        graph, load_s = timed(lambda p=path: load_model(p), repeat)
        row: dict[str, Any] = {"model": label, "nodes": graph.num_nodes, "edges": graph.num_edges, "load_s": load_s}

        # Passes are applied to fresh copies so every repetition sees the same input.
        pass_times: dict[str, list[float]] = {}
        final = graph
        for _ in range(repeat):
            work = graph.copy()
            pipeline = Pipeline.from_config(passes + HIGHLIGHT)
            final = pipeline.run(work)
            for report in pipeline.reports:
                pass_times.setdefault(report.name, []).append(report.seconds)
        row["passes_s"] = {name: statistics.median(values) for name, values in pass_times.items()}
        row["transform_s"] = sum(row["passes_s"].values())
        row["nodes_after"], row["edges_after"] = final.num_nodes, final.num_edges

        for variant, g in (("raw", graph), ("simplified", final)):
            renderer = GraphvizRenderer(GraphvizRenderOptions(timeout=layout_timeout, edge_labels=variant != "raw"))
            _, row[f"dot_source_{variant}_s"] = timed(lambda r=renderer, gg=g: r.to_dot(gg), repeat)
            try:
                renderer.render(g, out_dir / f"{path.parent.name}_{variant}.svg")
                row[f"layout_{variant}_s"] = renderer.stats.layout_seconds
            except RenderError as exc:
                row[f"layout_{variant}_s"] = None
                row[f"layout_{variant}_error"] = str(exc)
        rows.append(row)
        print(json.dumps(row, indent=1))
    return rows


# ------------------------------------------------------------ synthetic graphs
def synthetic_transformer(num_layers: int) -> Graph:
    """Transformer-like graph: per layer 4 fp16 weight matmuls with decompression, norm, residuals.

    About 50 nodes and 60 edges per layer, with shared Constants and a mask read by all layers.
    """
    g = Graph(f"synthetic_{num_layers}")
    f32 = "f32"
    x = g.add_node("input_ids", "Parameter").node_id
    mask = g.add_node("attention_mask", "Parameter").node_id
    g.mark_input(x)
    g.mark_input(mask)
    eps = g.add_node("eps", "Constant").node_id  # shared by all layers
    hidden = x
    hidden_shape = TensorInfo(f32, (1, "?", 2048))
    for i in range(num_layers):
        scope = f"__module.model.layers.{i}"
        # RMSNorm
        pw = g.add_node(f"{scope}.norm/Power", "Power").node_id
        two = g.add_node(f"{scope}.norm/two", "Constant").node_id
        mean = g.add_node(f"{scope}.norm/ReduceMean", "ReduceMean").node_id
        axes = g.add_node(f"{scope}.norm/axes", "Constant").node_id
        add_eps = g.add_node(f"{scope}.norm/Add", "Add").node_id
        sqrt = g.add_node(f"{scope}.norm/Sqrt", "Sqrt").node_id
        div = g.add_node(f"{scope}.norm/Divide", "Divide").node_id
        g.add_edge(hidden, 0, pw, 0, hidden_shape)
        g.add_edge(two, 0, pw, 1, TensorInfo(f32, ()))
        g.add_edge(pw, 0, mean, 0, hidden_shape)
        g.add_edge(axes, 0, mean, 1, TensorInfo("i64", (1,)))
        g.add_edge(mean, 0, add_eps, 0, TensorInfo(f32, (1, "?", 1)))
        g.add_edge(eps, 0, add_eps, 1, TensorInfo(f32, ()))
        g.add_edge(add_eps, 0, sqrt, 0, TensorInfo(f32, (1, "?", 1)))
        g.add_edge(hidden, 0, div, 0, hidden_shape)
        g.add_edge(sqrt, 0, div, 1, TensorInfo(f32, (1, "?", 1)))
        current = div
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            w = g.add_node(f"{scope}.{proj}/weight", "Constant").node_id
            cvt = g.add_node(f"{scope}.{proj}/Convert", "Convert").node_id
            mm = g.add_node(f"{scope}.{proj}/MatMul", "MatMul", {"transpose_a": "false", "transpose_b": "true"}).node_id
            g.add_edge(w, 0, cvt, 0, TensorInfo("f16", (2048, 2048)))
            g.add_edge(cvt, 0, mm, 1, TensorInfo(f32, (2048, 2048)))
            g.add_edge(current, 0, mm, 0, hidden_shape)
            current = mm
        attn = g.add_node(f"{scope}.self_attn/Softmax", "Softmax").node_id
        g.add_edge(current, 0, attn, 0, hidden_shape)
        masked = g.add_node(f"{scope}.self_attn/Add_mask", "Add").node_id
        g.add_edge(attn, 0, masked, 0, hidden_shape)
        g.add_edge(mask, 0, masked, 1, TensorInfo("boolean", (1, "?")))
        residual = g.add_node(f"{scope}/Add_residual", "Add").node_id
        g.add_edge(hidden, 0, residual, 0, hidden_shape)
        g.add_edge(masked, 0, residual, 1, hidden_shape)
        hidden = residual
    out = g.add_node("logits", "Result").node_id
    g.mark_output(out)
    g.add_edge(hidden, 0, out, 0, hidden_shape)
    return g


def bench_synthetic(layer_counts: list[int], repeat: int) -> list[dict[str, Any]]:
    rows = []
    for layers in layer_counts:
        graph, build_s = timed(lambda n=layers: synthetic_transformer(n), repeat)
        row: dict[str, Any] = {"layers": layers, "nodes": graph.num_nodes, "edges": graph.num_edges, "build_s": build_s}
        _, row["copy_s"] = timed(graph.copy, repeat)
        _, row["topological_order_s"] = timed(graph.topological_order, repeat)
        for name, config in (
            ("hide-constants", [{"pass": "hide-constants"}]),
            ("fold+hide", SIMPLIFY),
            (
                "highlight (exact, 10 names)",
                [
                    {
                        "pass": "highlight",
                        "options": {"names": [f"__module.model.layers.{i}.q_proj/MatMul" for i in range(10)]},
                    }
                ],
            ),
            ("group-scopes", [{"pass": "group-scopes"}]),
            ("overview (fold+hide+collapse+detach)", OVERVIEW),
        ):
            # Each repetition runs on a fresh copy; only the pass time itself is reported.
            pass_seconds = []
            for _ in range(repeat):
                work = graph.copy()
                gc.collect()
                pipeline = Pipeline.from_config(config)
                result = pipeline.run(work)
                pass_seconds.append(sum(r.seconds for r in pipeline.reports))
            row[f"{name}_s"] = statistics.median(pass_seconds)
            row[f"{name}_nodes_after"] = result.num_nodes
        renderer = GraphvizRenderer()
        _, row["dot_source_s"] = timed(lambda r=renderer, g=graph: r.to_dot(g), repeat)

        tracemalloc.start()
        g2 = synthetic_transformer(layers)
        _, build_peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        Pipeline.from_config(SIMPLIFY).run(g2)
        _, pass_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        row["graph_memory_mb"] = round(build_peak / 2**20, 1)
        row["fold+hide_peak_extra_mb"] = round(max(pass_peak - build_peak, 0) / 2**20, 2)
        rows.append(row)
        print(json.dumps(row, indent=1))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=ROOT.parent / "models")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "results.json")
    parser.add_argument("--layout-timeout", type=float, default=900)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--layers", type=int, nargs="*", default=[100, 400, 1000, 4000])
    parser.add_argument("--skip-real", action="store_true")
    args = parser.parse_args()

    results: dict[str, Any] = {"environment": environment()}
    if args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        results = {**previous, **results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.skip_real:
        results["real_models"] = bench_real(args.models, args.layout_timeout, args.output.parent / "svg", args.repeat)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["synthetic"] = bench_synthetic(args.layers, args.repeat)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"written {args.output}")


if __name__ == "__main__":
    main()
