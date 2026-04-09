#!/usr/bin/env python3
"""Create a dynamic-batch copy of the Sonic decoder ONNX.

This script does not modify the original model. It only rewrites the first
dimension of the graph input/output tensors from a fixed `1` to a symbolic
batch dimension.
"""

import argparse
from pathlib import Path

import onnx

LOCAL_SONIC_RELEASE = Path(__file__).resolve().parents[3] / "resources" / "sonic" / "policy" / "release"

DEFAULT_INPUT = str(LOCAL_SONIC_RELEASE / "model_decoder.onnx")
DEFAULT_OUTPUT = str(LOCAL_SONIC_RELEASE / "model_decoder_dynamic_batch.onnx")


def parse_args():
    parser = argparse.ArgumentParser(description="Create a dynamic-batch copy of the Sonic decoder ONNX.")
    parser.add_argument("--input-model", default=DEFAULT_INPUT, help="Path to the original batch=1 decoder ONNX.")
    parser.add_argument("--output-model", default=DEFAULT_OUTPUT, help="Path to save the rewritten dynamic-batch ONNX.")
    parser.add_argument("--batch-symbol", default="batch", help="Symbolic name for the batch dimension.")
    return parser.parse_args()


def set_dynamic_first_dim(value_info, symbol):
    shape = value_info.type.tensor_type.shape
    if len(shape.dim) == 0:
        raise ValueError(f"Tensor {value_info.name} has no shape dims.")
    dim0 = shape.dim[0]
    dim0.ClearField("dim_value")
    dim0.dim_param = symbol


def main():
    args = parse_args()

    input_model = Path(args.input_model).resolve()
    output_model = Path(args.output_model).resolve()
    output_model.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(input_model))

    for value_info in model.graph.input:
        set_dynamic_first_dim(value_info, args.batch_symbol)
    for value_info in model.graph.output:
        set_dynamic_first_dim(value_info, args.batch_symbol)

    onnx.checker.check_model(model)
    onnx.save(model, str(output_model))

    reloaded = onnx.load(str(output_model))
    print("Saved dynamic-batch decoder:")
    print("  input_model :", input_model)
    print("  output_model:", output_model)
    print("  inputs      :", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in reloaded.graph.input])
    print("  outputs     :", [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in reloaded.graph.output])


if __name__ == "__main__":
    main()
