"""Replace MAXIM's TensorFlow antialias resize nodes with ONNX resize nodes."""

from collections import defaultdict

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def attributes(node):
    return {item.name: helper.get_attribute_value(item) for item in node.attribute}


def adapt(graph):
    nodes = graph.graph.node
    producers = {name: node for node in nodes for name in node.output}
    consumers = defaultdict(list)
    for node in nodes:
        for name in node.input:
            consumers[name].append(node)
    constants = {value.name: value for value in graph.graph.initializer}
    for name, values in (
        ("maxim_patch_starts", [0]),
        ("maxim_patch_ends", [2]),
        ("maxim_patch_axes", [0]),
        ("maxim_patch_steps", [1]),
    ):
        graph.graph.initializer.append(
            numpy_helper.from_array(np.asarray(values, dtype=np.int64), name)
        )
    before_resize = {}
    replaced = set()
    for op in nodes:
        if op.op_type != "ScaleAndTranslate":
            continue
        source, target_size, _, translation = op.input
        (result,) = op.output
        layout = producers[source]
        (output_layout,) = consumers[result]
        if (
            attributes(op) != {"antialias": 1, "kernel_type": b"triangle"}
            or layout.op_type != "Transpose"
            or attributes(layout).get("perm") != [0, 2, 3, 1]
            or output_layout.op_type != "Transpose"
            or attributes(output_layout).get("perm") != [0, 3, 1, 2]
            or not np.equal(numpy_helper.to_array(constants[translation]), 0).all()
        ):
            raise ValueError(f"Unsupported resize layout or kernel in {op.name}")
        (value,) = layout.input
        (output,) = output_layout.output
        prefix = f"maxim_resize_patch_{len(replaced):02}"
        shape, batch_channel, target_i64, sizes = (
            f"{prefix}_{name}"
            for name in ("shape", "batch_channel", "size_i64", "sizes")
        )
        before_resize[output_layout.name] = [
            helper.make_node("Shape", [value], [shape], name=f"{prefix}_Shape"),
            helper.make_node(
                "Slice",
                [
                    shape,
                    "maxim_patch_starts",
                    "maxim_patch_ends",
                    "maxim_patch_axes",
                    "maxim_patch_steps",
                ],
                [batch_channel],
                name=f"{prefix}_SliceNC",
            ),
            helper.make_node(
                "Cast",
                [target_size],
                [target_i64],
                name=f"{prefix}_CastSize",
                to=TensorProto.INT64,
            ),
            helper.make_node(
                "Concat",
                [batch_channel, target_i64],
                [sizes],
                name=f"{prefix}_ConcatSizes",
                axis=0,
            ),
            helper.make_node(
                "Resize",
                [value, "", "", sizes],
                [output],
                name=f"{prefix}_Resize",
                coordinate_transformation_mode="half_pixel",
                mode="linear",
            ),
        ]
        replaced.add(op.name)
    if len(replaced) != 54:
        raise ValueError(f"Expected 54 MAXIM antialias resizes, found {len(replaced)}")
    result = []
    for node in nodes:
        if node.name in before_resize:
            result.extend(before_resize[node.name])
        elif node.name not in replaced:
            result.append(node)
    del nodes[:]
    nodes.extend(result)
    onnx.checker.check_model(graph)
    return graph
