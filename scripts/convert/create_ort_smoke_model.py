#!/usr/bin/env python3
"""Create a tiny Identity ONNX model used only by the Android ORT smoke test."""
from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
    identity = helper.make_node("Identity", ["input"], ["output"], name="identity")
    graph = helper.make_graph(
        [identity], "mobilei2v_android_ort_smoke", [input_info], [output_info]
    )
    model = helper.make_model(
        graph,
        producer_name="MobileI2VConsole",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, args.output)
    print(f"Created {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
