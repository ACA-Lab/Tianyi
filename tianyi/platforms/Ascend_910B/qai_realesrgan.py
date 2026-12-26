"""Execute Qualcomm's FP32 Real-ESRGAN exports with PyTorch NPU operators."""

import json
from collections import Counter
from pathlib import Path

import onnx
import torch
from torch.nn import functional as F

from tianyi.models import qai_realesrgan
from tianyi.platforms.Ascend_910B.device import use_fp32


def operation(node, constants):
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    kind = node.op_type
    if kind == "Conv":
        if (attrs["pads"], attrs["strides"], attrs["dilations"], attrs["group"]) != (
            [1] * 4,
            [1, 1],
            [1, 1],
            1,
        ):
            raise ValueError("Expected a stride-one convolution with one-pixel padding")
        return lambda x, w, b: F.conv2d(x, w, b, padding=1)
    if kind == "Resize":
        scale = constants[node.input[2]].tolist()
        if (
            (
                attrs["mode"],
                attrs["coordinate_transformation_mode"],
                attrs["nearest_mode"],
            )
            != (b"nearest", b"asymmetric", b"floor")
            or scale[:2] != [1, 1]
            or scale[2] != scale[3]
        ):
            raise ValueError("Expected uniform nearest-neighbor upsampling")
        return lambda x, *_: F.interpolate(x, scale_factor=scale[2], mode="nearest")
    if kind == "DepthToSpace" and attrs["mode"] == b"CRD":
        return lambda x: F.pixel_shuffle(x, attrs["blocksize"])
    if kind == "PRelu":
        return lambda x, slope: torch.where(x >= 0, x, x * slope)
    if kind == "LeakyRelu":
        return lambda x: F.leaky_relu(x, attrs["alpha"])
    if kind == "Concat":
        return lambda *xs: torch.cat(xs, dim=attrs["axis"])
    if kind == "Add":
        return torch.add
    if kind == "Mul":
        return torch.mul
    if kind == "Clip":
        low, high = (constants[k].item() for k in node.input[1:])
        return lambda x, *_: x.clamp(low, high)
    raise ValueError(f"Unsupported Real-ESRGAN operator: {kind}")


class Graph:
    def __init__(self, graph):
        constants = {
            v.name: onnx.numpy_helper.to_array(v).copy() for v in graph.initializer
        }
        self.weights = {
            k: torch.from_numpy(v).to("npu:0") for k, v in constants.items()
        }
        self.ops = []
        self.uses = Counter()
        for node in graph.node:
            # Resize leaves the optional ROI input empty.
            inputs = tuple(key for key in node.input if key)
            self.uses.update(inputs)
            self.ops.append((operation(node, constants), inputs, node.output[0]))

    def __call__(self, image):
        data = dict(self.weights, image=image)
        uses = self.uses.copy()
        for op, inputs, name in self.ops:
            data[name] = op(*(data[k] for k in inputs))
            # Release each feature map after its last residual connection.
            for k in inputs:
                uses[k] -= 1
                if uses[k] == 0:
                    del data[k]
        return data["upscaled_image"]


def load(name):
    use_fp32()
    path = Path(qai_realesrgan.__file__).parent / name / "config.json"
    model = qai_realesrgan.download_model(json.loads(path.read_text()))
    return Graph(onnx.load(model).graph)


@torch.inference_mode()
def upscale(model, image):
    tensor = torch.from_numpy(qai_realesrgan.model_input(image)).to("npu:0")
    return qai_realesrgan.output_image(model(tensor).cpu().numpy())
