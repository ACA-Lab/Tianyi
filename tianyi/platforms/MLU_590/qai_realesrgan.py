"""Execute Qualcomm Real-ESRGAN ONNX graphs on MLU590."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from PIL import Image
from torch.nn import functional as F

from tianyi.models.qai_realesrgan import download_model

MODELS = Path(__file__).resolve().parents[2] / "models"
DEVICE = torch.device("mlu:0")


def convolve(x, weight, bias=None, **attrs):
    return F.conv2d(
        x,
        weight,
        bias,
        stride=tuple(attrs.get("strides", (1, 1))),
        padding=tuple(attrs.get("pads", (0, 0, 0, 0))[:2]),
        dilation=tuple(attrs.get("dilations", (1, 1))),
        groups=attrs.get("group", 1),
    )


def _resize(x, scales, **attrs):
    return F.interpolate(
        x, scale_factor=tuple(float(value) for value in scales[-2:]), mode="nearest"
    )


def _depth_to_space(x, *, blocksize, mode):
    if mode != b"CRD":
        raise ValueError("Expected CRD depth-to-space in the Qualcomm graph")
    n, channels, height, width = x.shape
    out_channels = channels // blocksize**2
    x = x.reshape(n, out_channels, blocksize, blocksize, height, width)
    return x.permute(0, 1, 4, 2, 5, 3).reshape(
        n, out_channels, height * blocksize, width * blocksize
    )


OPERATORS = {
    "Conv": convolve,
    "PRelu": lambda x, weight: F.prelu(x, weight.reshape(-1)),
    "Resize": _resize,
    "DepthToSpace": _depth_to_space,
    "Add": torch.add,
}


class Graph:
    def __init__(self, path, operators):
        graph = onnx.load(str(path), load_external_data=True).graph
        self.weights = {
            item.name: torch.from_numpy(
                np.array(onnx.numpy_helper.to_array(item), copy=True)
            ).to(DEVICE)
            for item in graph.initializer
        }
        self.nodes = [
            (
                operators[node.op_type],
                [name for name in node.input if name],
                node.output[0],
                {
                    attr.name: onnx.helper.get_attribute_value(attr)
                    for attr in node.attribute
                },
            )
            for node in graph.node
        ]
        self.output = graph.output[0].name
        self.uses = Counter(
            name
            for _, names, _, _ in self.nodes
            for name in names
            if name not in self.weights
        )

    def __call__(self, image):
        values = {**self.weights, "image": image}
        uses = self.uses.copy()
        for operation, inputs, output, attrs in self.nodes:
            values[output] = operation(*(values[name] for name in inputs), **attrs)
            for name in inputs:
                if name in uses:
                    uses[name] -= 1
                    if uses[name] == 0 and name != self.output:
                        del values[name]
        return values[self.output]


def load_graph(model, operators=OPERATORS):
    return Graph(
        download_model(json.loads((MODELS / model / "config.json").read_text())),
        operators,
    )


@torch.inference_mode()
def upscale(graph, image):
    if image.size != (128, 128):
        raise ValueError("The Qualcomm ONNX export expects a 128 × 128 input")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    result = graph(torch.from_numpy(rgb.transpose(2, 0, 1)[None].copy()).to(DEVICE))
    pixels = result[0].clamp(0, 1).permute(1, 2, 0).mul(255).round()
    return Image.fromarray(pixels.to(torch.uint8).cpu().numpy())
