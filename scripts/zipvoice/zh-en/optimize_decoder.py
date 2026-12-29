#!/usr/bin/env python3
"""Fuse the released ZipVoice Distill INT8 decoder for Linux x86-64."""

import argparse
import hashlib
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper

# The node names and subgraphs below are specific to decoder.int8.onnx from
# sherpa-onnx-zipvoice-distill-int8-zh-en-emilia. Never rewrite unknown graphs.
DECODER_SHA256 = "3cc2e08a96610d7ea1b227398e97cdbbe0414499741d3aec0b8113db2a2ab251"


def optimize(data: bytes) -> onnx.ModelProto:
    """Replace repeated subgraphs with calls that include portable ONNX bodies."""
    if hashlib.sha256(data).hexdigest() != DECODER_SHA256:
        raise ValueError(
            "Expected the original sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/decoder.int8.onnx"
        )

    model = onnx.load_from_string(data)
    graph = model.graph
    producers = {out: n for n in graph.node for out in n.output}
    functions = {}
    replacements = {}
    removed = set()

    def fuse(node, name, inputs, length=None):
        # Collect all producers up to the inputs of this operator.
        body = {}

        def visit(value):
            if value in inputs or value == length or value in body:
                return
            parent = producers[value]
            for arg in parent.input:
                visit(arg)
            body[value] = parent

        output = node.output[0]
        visit(output)
        removed.update(body)
        replacements[output] = helper.make_node(
            name, inputs, [output], domain="zipvoice", name=node.name
        )
        if name in functions:
            return

        nodes = []
        if length:
            # Derive T from the scores instead of the upstream projection.
            nodes = [
                helper.make_node("Shape", [inputs[0]], ["shape"]),
                helper.make_node(
                    "Constant",
                    [],
                    ["axis"],
                    value=helper.make_tensor("axis", TensorProto.INT64, [], [2]),
                ),
                helper.make_node("Gather", ["shape", "axis"], [length]),
            ]
        functions[name] = helper.make_function(
            "zipvoice",
            name,
            inputs,
            [output],
            nodes + list(body.values()),
            list(model.opset_import),
        )

    for node in graph.node:
        if node.name.endswith("/out_proj/Sub_2"):
            prefix = node.name.rsplit("/", 1)[0]
            offset = producers[prefix + "/Sub_output_0"].input[1]
            shift = numpy_helper.to_array(producers[offset].attribute[0].t).item()
            x = producers[prefix + "/Cast_output_0"].input[0]
            fuse(node, {4: "SwooshL", 1: "SwooshR"}[shift], [x])
        elif node.name.endswith("/self_attn_weights/Add_1"):
            prefix = node.name.rsplit("/", 1)[0]
            fuse(
                node,
                "RelativeShiftAdd",
                [prefix + "/MatMul_output_0", prefix + "/MatMul_1_output_0"],
                prefix + "/Gather_output_0",
            )

    nodes = []
    for node in graph.node:
        out = node.output[0]
        if out in replacements:
            nodes.append(replacements[out])
        elif out not in removed:
            nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    for i in reversed(range(len(graph.value_info))):
        key = graph.value_info[i].name
        if key in removed and key not in replacements:
            del graph.value_info[i]
    model.functions.extend(functions.values())
    model.opset_import.append(helper.make_opsetid("zipvoice", 1))
    onnx.checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "decoder", type=Path, help="Path to the original decoder.int8.onnx"
    )
    parser.add_argument("output", type=Path, help="New .onnx file (must not exist)")
    args = parser.parse_args()
    model = optimize(args.decoder.read_bytes())
    with args.output.open("xb") as f:
        f.write(model.SerializeToString())


if __name__ == "__main__":
    main()
