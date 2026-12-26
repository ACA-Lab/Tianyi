"""Run the original TripoSR-iOS ONNX operators with PyTorch tensors."""

from collections import Counter

import numpy as np
import onnx
import torch
from torch.nn import functional as F


class OnnxGraph:
    def __init__(self, path, device):
        self.device = device
        graph = onnx.load(path, load_external_data=False).graph
        self.output = graph.output[0].name
        self.initializers = {}
        for initializer in graph.initializer:
            array = onnx.numpy_helper.to_array(initializer, base_dir=str(path.parent))
            tensor = torch.from_numpy(np.array(array, copy=True))
            self.initializers[initializer.name] = (
                tensor.to(device) if tensor.is_floating_point() else tensor
            )
        self.nodes = [
            (
                node,
                {
                    attr.name: onnx.helper.get_attribute_value(attr)
                    for attr in node.attribute
                },
            )
            for node in graph.node
        ]
        self.uses = Counter(name for node in graph.node for name in node.input if name)

    @torch.inference_mode()
    def run(self, _outputs, inputs):
        values = dict(self.initializers)
        values.update(
            (name, torch.from_numpy(array.copy()).to(self.device))
            for name, array in inputs.items()
        )
        uses = self.uses.copy()
        for node, attributes in self.nodes:
            args = [values[name] if name else None for name in node.input]
            result = apply(node.op_type, args, attributes)
            values.update(
                zip(node.output, result if isinstance(result, tuple) else (result,))
            )
            for name in filter(None, node.input):
                uses[name] -= 1
                if uses[name] == 0:
                    del values[name]
        return [values[self.output].cpu().numpy()]


def apply(op, inputs, attrs):
    tensor = inputs[0]
    if op == "Add":
        return tensor + inputs[1]
    if op == "Sub":
        return tensor - inputs[1]
    if op == "Mul":
        return tensor * inputs[1]
    if op == "Div":
        return torch.div(
            tensor,
            inputs[1],
            rounding_mode=None if tensor.is_floating_point() else "trunc",
        )
    if op == "MatMul":
        return tensor @ inputs[1]
    if op == "Gemm":
        return F.linear(tensor, inputs[1], inputs[2])
    if op == "Sigmoid":
        return tensor.sigmoid()
    if op == "Erf":
        return tensor.erf()
    if op == "Softmax":
        return tensor.softmax(attrs["axis"])
    if op == "Shape":
        shape = tensor.shape[attrs.get("start", 0) : attrs.get("end")]
        return torch.tensor(shape, dtype=torch.int64)
    if op == "Transpose":
        return tensor.permute(attrs["perm"])
    if op == "Concat":
        return torch.cat(inputs, attrs["axis"])
    if op == "Expand":
        shape = torch.broadcast_shapes(tensor.shape, tuple(inputs[1].tolist()))
        return tensor.expand(shape)
    if op == "Reshape":
        shape = inputs[1].tolist()
        if not attrs.get("allowzero"):
            shape = [
                tensor.shape[i] if size == 0 else size for i, size in enumerate(shape)
            ]
        return tensor.reshape(shape)
    if op == "Unsqueeze":
        for dim in sorted(inputs[1].tolist()):
            tensor = tensor.unsqueeze(dim)
        return tensor
    if op == "Slice":
        starts, ends = inputs[1].tolist(), inputs[2].tolist()
        axes = inputs[3].tolist() if len(inputs) > 3 else range(len(starts))
        steps = inputs[4].tolist() if len(inputs) > 4 else [1] * len(starts)
        slices = [slice(None)] * tensor.ndim
        for axis, start, end, step in zip(axes, starts, ends, steps):
            slices[axis] = slice(start, end, step)
        return tensor[tuple(slices)]
    if op == "Split":
        return tensor.chunk(2, dim=attrs["axis"])
    if op in ("Conv", "ConvTranspose"):
        convolution = F.conv2d if op == "Conv" else F.conv_transpose2d
        return convolution(*inputs, stride=attrs["strides"])
    if op == "LayerNormalization":
        return F.layer_norm(
            tensor, (tensor.shape[-1],), inputs[1], inputs[2], eps=attrs["epsilon"]
        )
    if op == "InstanceNormalization":
        return F.instance_norm(
            tensor, weight=inputs[1], bias=inputs[2], eps=attrs["epsilon"]
        )
    if op == "Resize":
        interpolation = (
            {"size": inputs[3].tolist()[2:]}
            if len(inputs) > 3 and inputs[3] is not None
            else {"scale_factor": inputs[2].tolist()[2:]}
        )
        return F.interpolate(
            tensor, **interpolation, mode="bicubic", align_corners=False
        )
    raise NotImplementedError(op)
