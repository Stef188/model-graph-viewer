"""CLI and end-to-end tests: OpenVINO model -> passes -> SVG."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from conftest import ROOT
from conftest import requires_dot

from mgv import HideConstantsPass
from mgv import HighlightNodesPass
from mgv import visualize
from mgv.cli import main

SVG_NS = "{http://www.w3.org/2000/svg}"


def _ids(svg: Path) -> set[str]:
    root = ET.parse(svg).getroot()
    return {g.get("id") for g in root.iter(f"{SVG_NS}g") if g.get("id")}


@requires_dot
def test_e2e_python_api(toy_models: dict[str, Path], tmp_path: Path):
    out = tmp_path / "edge_cases.svg"
    result = visualize(
        toy_models["edge_cases"],
        out,
        [HideConstantsPass(), HighlightNodesPass(names=["dup"])],
        validate=True,
    )
    assert result.output_path == out and out.stat().st_size > 0
    assert result.nodes_loaded == 12 and result.edges_loaded == 13
    assert result.graph.num_nodes == 10 and result.graph.num_edges == 10
    assert [r.name for r in result.pass_reports] == ["hide-constants", "highlight"]
    assert result.timings.total_seconds > 0
    highlighted = {f"node{n.node_id}" for n in result.graph.nodes if n.visual.border_color == "red"}
    assert len(highlighted) == 2 and highlighted <= _ids(out)
    text = out.read_text(encoding="utf-8")
    assert "(shared:" in text and 'stroke="red"' in text


@requires_dot
def test_cli_without_passes(toy_models: dict[str, Path], tmp_path: Path, capsys):
    out = tmp_path / "plain.svg"
    assert main(["--model", str(toy_models["starter"]), "--output", str(out)]) == 0
    assert {"node0", "node5"} <= _ids(out)
    assert "Loaded" in capsys.readouterr().out


@requires_dot
def test_cli_passes_with_options_and_dot_output(toy_models: dict[str, Path], tmp_path: Path, capsys):
    out = tmp_path / "simple.svg"
    dot = tmp_path / "simple.dot"
    code = main(
        [
            "-m",
            str(toy_models["fp16_weights"]),
            "-o",
            str(out),
            "--passes",
            "fold-constant-subgraphs,hide-constants,highlight",
            "--highlight-names",
            "proj",
            "--highlight-color",
            "blue",
            "--dot-output",
            str(dot),
            "--validate",
        ]
    )
    assert code == 0
    text = dot.read_text(encoding="utf-8")
    assert "[1]: fp16→fp32[128, 64]" in text and 'color="blue"' in text
    assert "Convert" not in text.split("->")[0] or "Convert #" not in text
    stdout = capsys.readouterr().out
    assert stdout.index("fold-constant-subgraphs") < stdout.index("hide-constants") < stdout.index("highlight")


@requires_dot
def test_cli_config_file_and_disable(toy_models: dict[str, Path], tmp_path: Path):
    config = tmp_path / "pipeline.json"
    config.write_text(
        json.dumps(
            {
                "passes": [
                    {"pass": "hide-constants"},
                    {"pass": "highlight", "options": {"names": ["matmul"]}},
                ]
            }
        ),
        encoding="utf-8",
    )
    dot = tmp_path / "g.dot"
    args = ["-m", str(toy_models["starter"]), "-o", str(tmp_path / "g.svg"), "--config", str(config), "-q"]
    assert main([*args, "--dot-output", str(dot)]) == 0
    assert 'color="red"' in dot.read_text(encoding="utf-8")
    assert main([*args, "--dot-output", str(dot), "--disable", "highlight"]) == 0
    assert 'color="red"' not in dot.read_text(encoding="utf-8")
    # A command-line option overrides the config file.
    assert main([*args, "--dot-output", str(dot), "--highlight-color", "green"]) == 0
    assert 'color="green"' in dot.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("argv_tail", "message"),
    [
        (["--passes", "no-such-pass"], "Unknown pass"),
        (["--highlight-names", "x"], "not selected"),
        (["--passes", "highlight", "--highlight-regex", "maybe"], "expected true/false"),
        (["--graph-attr", "novalue", "--passes", ""], "KEY=VALUE"),
    ],
)
def test_cli_invalid_arguments(toy_models: dict[str, Path], tmp_path: Path, capsys, argv_tail, message):
    code = main(["-m", str(toy_models["starter"]), "-o", str(tmp_path / "x.svg"), *argv_tail])
    assert code == 1
    assert message in capsys.readouterr().err


def test_cli_missing_model_and_bad_files(tmp_path: Path, capsys):
    assert main(["-m", str(tmp_path / "missing.xml")]) == 1
    assert "not found" in capsys.readouterr().err
    bad = tmp_path / "model.txt"
    bad.write_text("x", encoding="utf-8")
    assert main(["-m", str(bad)]) == 1
    assert "Unsupported model file" in capsys.readouterr().err
    config = tmp_path / "bad.json"
    config.write_text("{not json", encoding="utf-8")
    assert main(["-m", str(bad), "--config", str(config)]) == 1
    assert "Invalid JSON" in capsys.readouterr().err


def test_cli_requires_model(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
    assert "--model is required" in capsys.readouterr().err


def test_cli_list_passes(capsys):
    assert main(["--list-passes"]) == 0
    out = capsys.readouterr().out
    for name in ("highlight", "hide-constants", "fold-constant-subgraphs", "collapse-scopes", "group-scopes"):
        assert name in out
    assert "--highlight-names" in out


@requires_dot
def test_entry_script_runs(toy_models: dict[str, Path], tmp_path: Path):
    out = tmp_path / "script.svg"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "model_graph_viewer.py"), "-m", str(toy_models["starter"]), "-o", str(out), "-q"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert completed.returncode == 0, completed.stderr
    assert out.exists()
