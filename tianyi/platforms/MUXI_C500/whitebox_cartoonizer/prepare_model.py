"""Export the public White-box SavedModel for C500 inference."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from filelock import FileLock
from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HOME
from onnx import helper


def export(saved_model, output):
    graph_path = output.with_name("whitebox.onnx")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tf2onnx.convert",
            "--saved-model",
            str(saved_model),
            "--signature_def",
            "serving_default",
            "--opset",
            "15",
            "--output",
            str(graph_path),
        ],
        check=True,
    )
    model = onnx.load(graph_path)

    resize_nodes = [node for node in model.graph.node if node.op_type == "Resize"]
    for node, name in zip(resize_nodes, ("Resize__120", "Resize__165"), strict=True):
        node.name = name
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        attributes = {
            attr.name: helper.get_attribute_value(attr) for attr in node.attribute
        }
        if attributes.get("auto_pad") != b"SAME_UPPER":
            continue
        # The input crop makes the feature maps even at both stride-2 convolutions.
        kernel = attributes["kernel_shape"]
        stride = attributes.get("strides", [1, 1])
        total = [k - s for k, s in zip(kernel, stride, strict=True)]
        start = [pad // 2 for pad in total]
        end = [pad - left for pad, left in zip(total, start, strict=True)]
        node.attribute.remove(next(a for a in node.attribute if a.name == "auto_pad"))
        node.attribute.append(helper.make_attribute("pads", start + end))

    onnx.checker.check_model(model)
    onnx.save(model, output)


def prepare_checkpoint(snapshot):
    directory = Path(HF_HOME) / "tianyi" / "whitebox_cartoonizer" / snapshot["revision"]
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "whitebox_explicit_even_pad.onnx"
    with FileLock(f"{checkpoint}.lock"):
        if not checkpoint.is_file():
            with TemporaryDirectory(dir=directory) as work:
                output = Path(work) / checkpoint.name
                export(snapshot_download(**snapshot), output)
                output.replace(checkpoint)
    return checkpoint
