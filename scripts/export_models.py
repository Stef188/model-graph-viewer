"""Download/export the example models to OpenVINO IR (needs the extra export dependencies).

    pip install -r requirements-export.txt
    python scripts/export_models.py --output models

Models:
  tinyllama       TinyLlama-1.1B-Chat-v1.0, fp16 weights  (optimum-cli, ~2.2 GB)
  tinyllama-int8  TinyLlama-1.1B-Chat-v1.0, INT8 weight compression by NNCF (optimum-cli, ~1.1 GB)
  resnet18        torchvision ResNet-18 (random weights: only the structure matters)
  minilm          sentence-transformers/all-MiniLM-L6-v2, a 6-layer BERT encoder (optimum-cli, ~90 MB)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HF_EXPORTS = {
    "tinyllama": ["--model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "--weight-format", "fp16"],
    "tinyllama-int8": ["--model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "--weight-format", "int8"],
    "minilm": ["--model", "sentence-transformers/all-MiniLM-L6-v2", "--task", "feature-extraction"],
}


def export_hf(name: str, output: Path) -> None:
    target = output / name
    if (target / "openvino_model.xml").exists():
        print(f"{name}: already exported in {target}")
        return
    cmd = [sys.executable, "-m", "optimum.commands.optimum_cli", "export", "openvino", *HF_EXPORTS[name], str(target)]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def export_resnet18(output: Path) -> None:
    import openvino as ov
    import torch
    import torchvision

    target = output / "resnet18" / "resnet18.xml"
    if target.exists():
        print(f"resnet18: already exported in {target.parent}")
        return
    model = torchvision.models.resnet18(weights=None).eval()
    ov_model = ov.convert_model(model, example_input=torch.zeros(1, 3, 224, 224), input=[1, 3, 224, 224])
    target.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, target)  # weights compressed to fp16 by default
    print(f"resnet18: saved {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("models", nargs="*", default=["tinyllama", "tinyllama-int8", "resnet18", "minilm"])
    args = parser.parse_args()
    for name in args.models:
        if name == "resnet18":
            export_resnet18(args.output)
        elif name in HF_EXPORTS:
            export_hf(name, args.output)
        else:
            parser.error(f"unknown model {name!r}")


if __name__ == "__main__":
    main()
