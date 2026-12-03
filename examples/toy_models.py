"""Small OpenVINO models used by the tests and the examples.

Run ``python examples/toy_models.py OUTPUT_DIR`` to save them as OpenVINO IR.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.opset13 as ops


def starter_model() -> ov.Model:
    """The graph from starter_code.py: Input -> MatMul(W) -> Add(B) -> Output."""
    x = ops.parameter([1, 768], ov.Type.f32, name="input")
    weight = ops.constant(np.zeros((768, 1024), np.float32), name="weight")
    matmul = ops.matmul(x, weight, False, False, name="matmul")
    bias = ops.constant(np.zeros((1, 1024), np.float32), name="bias")
    add = ops.add(matmul, bias, name="add")
    return ov.Model([ops.result(add, name="output")], [x], "starter")


def edge_case_model() -> ov.Model:
    """Exercises the tricky cases of the assignment.

    - Split with two outputs feeding Add (out1 -> in0) and MatMul (out0 -> in0)
    - a Constant shared by two MatMuls (shared marker)
    - two edges between the same pair of nodes (Multiply(x, x))
    - duplicate node names ("dup")
    - dynamic and bounded dimensions
    - two model inputs and two outputs
    """
    x = ops.parameter(ov.PartialShape([-1, 8]), ov.Type.f32, name="x")
    y = ops.parameter(ov.PartialShape([ov.Dimension(1, 16), 4]), ov.Type.f32, name="y")
    split = ops.split(x, ops.constant(np.int64(1), name="split_axis"), 2, name="split")
    shared_weight = ops.constant(np.zeros((4, 4), np.float32), name="shared_weight")
    matmul = ops.matmul(split.output(0), shared_weight, False, False, name="matmul")
    add = ops.add(split.output(1), matmul, name="dup")
    square = ops.multiply(add, add, name="dup")  # two edges between the same nodes
    matmul_y = ops.matmul(y, shared_weight, False, False, name="matmul_y")
    relu = ops.relu(matmul_y, name="relu")
    outputs = [ops.result(square, name="out_main"), ops.result(relu, name="out_y")]
    return ov.Model(outputs, [x, y], "edge_cases")


def fp16_decompression_model() -> ov.Model:
    """Weights stored in fp16 and converted to fp32, like LLM exports with fp16 weights."""
    x = ops.parameter(ov.PartialShape([1, -1, 64]), ov.Type.f32, name="hidden")
    w16 = ops.constant(np.zeros((128, 64), np.float16), name="w_fp16")
    w32 = ops.convert(w16, ov.Type.f32, name="w_fp16/decompress")
    proj = ops.matmul(x, w32, False, True, name="proj")
    return ov.Model([ops.result(proj, name="out")], [x], "fp16_weights")


MODELS = {
    "starter": starter_model,
    "edge_cases": edge_case_model,
    "fp16_weights": fp16_decompression_model,
}


def save_all(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, build in MODELS.items():
        path = output_dir / f"{name}.xml"
        ov.save_model(build(), path, compress_to_fp16=False)
        paths.append(path)
    return paths


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models/toy")
    for saved in save_all(target):
        print(saved)
