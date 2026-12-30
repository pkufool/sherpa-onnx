#!/usr/bin/env python3
"""Optimize the ZipVoice Distill INT8 decoder for Linux x86-64 and Apple Silicon."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# The node names and subgraphs below are specific to decoder.int8.onnx from
# sherpa-onnx-zipvoice-distill-int8-zh-en-emilia. Never rewrite unknown graphs.
DECODER_SHA256 = "3cc2e08a96610d7ea1b227398e97cdbbe0414499741d3aec0b8113db2a2ab251"


def packed_linear(opsets) -> onnx.FunctionProto:
    """Reconstruct the original [K,N] weight for runtimes without SME."""
    nodes = [
        helper.make_node("Transpose", ["packed"], ["tiles"], perm=[1, 3, 0, 2]),
        helper.make_node("Flatten", ["tiles"], ["weight"], axis=2),
        helper.make_node("MatMulInteger", ["x", "weight", "zero"], ["acc"]),
        helper.make_node("Cast", ["acc"], ["dot"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["dot", "scale"], ["scaled"]),
        helper.make_node("Add", ["bias", "scaled"], ["y"]),
    ]
    return helper.make_function(
        "zipvoice",
        "PackedLinear",
        ["x", "packed", "zero", "scale", "bias", "sums"],
        ["y"],
        nodes,
        list(opsets),
    )


def optimize(data: bytes, *, sme: bool = False) -> onnx.ModelProto:
    """Replace repeated subgraphs with calls that include portable ONNX bodies.

    Args:
        data: Original ZipVoice Distill INT8 decoder bytes.
        sme: Pack the projection weights for 512-bit Arm SME.

    Returns:
        A checked model with the original input and output signatures.
    """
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
    if sme:
        weights = {w.name: w for w in graph.initializer}
        functions["PackedLinear"] = packed_linear(model.opset_import)

    def pack_projection(node):
        bias, product = node.input
        cast, scale = producers[product].input
        acc = producers[cast].input[0]
        x, weight, zero, weight_zero = producers[acc].input
        w = numpy_helper.to_array(weights[weight])
        k, n = w.shape
        if k % 16 or n % 16:
            return  # Skip the decoder's input and output projections.
        if numpy_helper.to_array(weights[weight_zero]).item() != 0:
            raise ValueError("PackedLinear requires symmetric INT8 weights")

        # Each 64-byte SME vector contains four weights for each of 16 outputs.
        blocks = w.reshape(k // 4, 4, n // 16, 16).transpose(2, 0, 3, 1)
        sums = numpy_helper.from_array(w.sum(axis=0, dtype=np.int32), weight + "_sums")
        graph.initializer.append(sums)
        weights[weight].CopyFrom(numpy_helper.from_array(blocks, weight))
        removed.update([acc, cast, product, weight_zero])
        replacements[node.output[0]] = helper.make_node(
            "PackedLinear",
            [x, weight, zero, scale, bias, sums.name],
            node.output,
            domain="zipvoice",
            name=node.name,
        )

    def extract(outputs, inputs):
        # Collect the subgraph in dependency order up to the specified inputs.
        body = {}

        def visit(value):
            if value in inputs or value in body:
                return
            parent = producers[value]
            for arg in parent.input:
                visit(arg)
            body[value] = parent

        for output in outputs:
            visit(output)
        removed.update(body)
        return list(body.values())

    def fuse(node, name, inputs, length=None):
        output = node.output[0]
        body = extract([output], inputs + [length] if length else inputs)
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
            nodes + body,
            list(model.opset_import),
        )

    slices = defaultdict(list)
    for node in graph.node:
        if (
            sme
            and node.name.endswith(("/in_proj/Add", "/out_proj/Add", "/out_proj/Add_1"))
            and node.input[0] in weights
        ):
            pack_projection(node)
        elif node.name.endswith("/out_proj/Sub_2"):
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
        elif node.op_type == "Slice" and node.input[0].endswith(
            "/in_proj/Add_output_0"
        ):
            slices[node.input[0]].append(node)

    # Each projection is partitioned along the channel axis. A single Split
    # avoids separate slices and the shape arithmetic exported by torch.chunk.
    widths = helper.make_tensor("qkp_widths", TensorProto.INT64, [3], [128, 128, 16])
    graph.initializer.append(widths)
    for source, group in slices.items():
        # Slice, Slice_1, Slice_2 are in channel order for this export.
        outputs = [n.output[0] for n in sorted(group, key=lambda n: n.name)]
        extract(outputs, [source])
        inputs = [source]
        if "/self_attn_weights/" in source:
            inputs.append(widths.name)
        replacements[outputs[0]] = helper.make_node("Split", inputs, outputs, axis=2)

    nodes = []
    for node in graph.node:
        out = node.output[0]
        if out in replacements:
            nodes.append(replacements[out])
        elif out not in removed:
            nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    removed.difference_update(out for n in replacements.values() for out in n.output)
    if sme:
        for i in reversed(range(len(graph.initializer))):
            if graph.initializer[i].name in removed:
                del graph.initializer[i]
    for i in reversed(range(len(graph.value_info))):
        if graph.value_info[i].name in removed:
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
    parser.add_argument(
        "--sme",
        action="store_true",
        help="Pack INT8 projections for 512-bit Arm SME on macOS (e.g. M4)",
    )
    args = parser.parse_args()
    model = optimize(args.decoder.read_bytes(), sme=args.sme)
    with args.output.open("xb") as f:
        f.write(model.SerializeToString())


if __name__ == "__main__":
    main()
