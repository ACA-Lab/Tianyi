"""Export the public White-box SavedModel for C500 inference."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnx import helper


def export(saved_model, output):
    with TemporaryDirectory(dir=output.parent) as directory:
        graph_path = Path(directory) / "whitebox.onnx"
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


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    tianyi = Path(__file__).resolve().parents[3]
    config = tianyi / "models/whitebox_cartoonizer/config.json"
    snapshot = json.loads(config.read_text())["snapshot"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(snapshot_download(**snapshot), args.output)


if __name__ == "__main__":
    main()
