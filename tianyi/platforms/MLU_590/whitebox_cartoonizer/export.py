"""Export the pinned SavedModel with explicit padding for aligned inputs."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from huggingface_hub import constants, snapshot_download
from onnx import helper


def adapt_padding(graph):
    for node in graph.graph.node:
        if node.op_type != "Conv":
            continue
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        if attrs.get("auto_pad") != b"SAME_UPPER":
            continue

        # The crop aligns both stride-2 convolution inputs to even sizes.
        stride = tuple(attrs.get("strides", (1, 1)))
        dilation = attrs.get("dilations", (1, 1))
        kernel = [
            (size - 1) * rate + 1
            for size, rate in zip(attrs["kernel_shape"], dilation, strict=True)
        ]
        total = [size - step for size, step in zip(kernel, stride, strict=True)]
        start = [pad // 2 for pad in total]
        end = [pad - left for pad, left in zip(total, start, strict=True)]
        kept = [
            attr for attr in node.attribute if attr.name not in {"auto_pad", "pads"}
        ]
        del node.attribute[:]
        node.attribute.extend(kept)
        node.attribute.append(helper.make_attribute("pads", start + end))
    return graph


def prepare_graph(snapshot):
    cache = Path(constants.HF_HOME) / "tianyi" / "whitebox-cartoonizer"
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / f"{snapshot['revision']}-opset17-mlu.onnx"
    if output.is_file():
        return output

    checkpoint = snapshot_download(**snapshot)
    with TemporaryDirectory(dir=cache) as tmp:
        export = Path(tmp) / "cartoonizer.onnx"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tf2onnx.convert",
                "--saved-model",
                checkpoint,
                "--tag",
                "serve",
                "--signature_def",
                "serving_default",
                "--opset",
                "17",
                "--output",
                str(export),
            ],
            env={
                **os.environ,
                "PYTHONPATH": "/opt/tianyi/maxim-export",
                "CUDA_VISIBLE_DEVICES": "",
                "TF_NUM_INTEROP_THREADS": "1",
                "TF_NUM_INTRAOP_THREADS": "1",
            },
            check=True,
        )
        graph = adapt_padding(onnx.load(export))
        onnx.checker.check_model(graph)
        onnx.save(graph, export)
        export.replace(output)
    return output
