"""Run the fixed 384 × 640 SVD-XT UNet graph with PyTorch operators."""

from collections import Counter
from dataclasses import dataclass

import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

DTYPES = {1: torch.float32, 7: torch.long, 9: torch.bool, 10: torch.float16}
ELEMENTWISE = {
    "Add": torch.add,
    "Sub": torch.sub,
    "Mul": torch.mul,
    "Equal": torch.eq,
    "Where": torch.where,
    "Sigmoid": torch.sigmoid,
    "Erf": torch.erf,
    "Cos": torch.cos,
    "Sin": torch.sin,
}


@dataclass
class SpatialAttention:
    query: torch.Tensor
    key: torch.Tensor

    def apply(self, value):
        # Keep the full 3,840-key softmax row, but materialize only five frames at once.
        chunks = []
        for q, k, v in zip(
            self.query.split(5), self.key.split(5), value.split(5), strict=True
        ):
            logits = torch.matmul(q.float(), k.float())
            weights = logits.softmax(dim=-1).to(v.dtype)
            chunks.append(torch.matmul(weights, v))
        return torch.cat(chunks)


def operation(op, attrs, x, *args):
    if op in ELEMENTWISE:
        return ELEMENTWISE[op](x, *args)
    if op == "MatMul":
        if isinstance(x, SpatialAttention):
            return x.apply(args[0])
        if x.ndim == 4 and x.shape[:3] == (50, 5, 3840) and args[0].size(-1) == 3840:
            return SpatialAttention(x, args[0])
        return torch.matmul(x, args[0])
    if op == "Softmax":
        return x if isinstance(x, SpatialAttention) else x.softmax(dim=-1)
    if op == "Div":
        rounding = None if x.is_floating_point() else "trunc"
        return torch.div(x, args[0], rounding_mode=rounding)
    if op == "Conv":
        conv = F.conv2d if x.ndim == 4 else F.conv3d
        return conv(
            x,
            *args,
            stride=attrs["strides"],
            padding=attrs["pads"][: x.ndim - 2],
            dilation=attrs["dilations"],
            groups=attrs["group"],
        )
    if op == "Gemm":
        return F.linear(x, *args)
    if op == "InstanceNormalization":
        return F.group_norm(x, x.size(1), *args, attrs["epsilon"])
    if op == "LayerNormalization":
        return F.layer_norm(x, (x.size(-1),), *args, attrs["epsilon"])
    if op == "Resize":
        return F.interpolate(
            x, scale_factor=tuple(args[1].tolist()[2:]), mode="nearest"
        )
    if op == "Cast":
        result = x.to(DTYPES[attrs["to"]])
        return (
            result.to("mlu") if result.is_floating_point() and result.is_cpu else result
        )
    if op == "Shape":
        return torch.tensor(x.shape, dtype=torch.long)
    if op == "ConstantOfShape":
        value = numpy_helper.to_array(attrs["value"])
        return torch.full(
            x.tolist(),
            value.item(),
            dtype=torch.from_numpy(value.copy()).dtype,
            device="mlu",
        )
    if op == "Concat":
        return torch.cat((x, *args), dim=attrs["axis"])
    if op == "Unsqueeze":
        return x.unsqueeze(args[0].item())
    if op == "Reshape":
        return x.reshape([n or x.size(i) for i, n in enumerate(args[0].tolist())])
    if op == "Slice":
        start, end, axes = (arg.tolist() for arg in args[:3])
        steps = args[3].tolist() if len(args) == 4 else [1] * len(axes)
        index = [slice(None)] * x.ndim
        for axis, lo, hi, step in zip(axes, start, end, steps, strict=True):
            index[axis] = slice(lo, hi, step)
        return x[tuple(index)]
    if op == "Gather":
        indices = args[0]
        if indices.ndim == 0:
            return x.select(attrs["axis"], indices.item())
        return torch.index_select(x, attrs["axis"], indices.to(x.device))
    if op == "Tile":
        return x.repeat(args[0].tolist())
    if op == "Expand":
        return x.expand(torch.broadcast_shapes(x.shape, tuple(args[0].tolist())))
    if op == "Transpose":
        return x.permute(attrs["perm"])
    if op == "Flatten":
        return x.flatten(0, 1).flatten(1)
    raise ValueError(f"Unexpected SVD-XT operator {op}")


def load_weights(graph, directory):
    # Resize scales and integer shape expressions are read as host metadata.
    scales = {node.input[2] for node in graph.node if node.op_type == "Resize"}
    tensors = {"": None}
    for weight in graph.initializer:
        array = numpy_helper.to_array(weight, base_dir=str(directory))
        tensor = torch.from_numpy(array.copy())
        if tensor.is_floating_point() and weight.name not in scales:
            tensor = tensor.to("mlu")
        tensors[weight.name] = tensor
    return tensors


class VideoUNet:
    def __init__(self, directory):
        graph = onnx.load(directory / "model.onnx", load_external_data=False).graph
        self.weights = load_weights(graph, directory)
        self.plan = []
        # Release each intermediate after its last consumer in the static graph.
        uses = Counter(name for node in graph.node for name in node.input)
        for node in graph.node:
            drop = []
            for name in node.input:
                uses[name] -= 1
                if uses[name] == 0:
                    drop.append(name)
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            (output,) = node.output
            self.plan.append((node.op_type, attrs, tuple(node.input), output, drop))

    def __call__(self, sample, timestep, embeddings, time_ids):
        values = self.weights.copy()
        values.update(
            sample=sample.half(),
            timestep=timestep.reshape(1).float(),
            encoder_hidden_states=embeddings.half(),
            added_time_ids=time_ids.half(),
        )
        with torch.autocast("mlu", enabled=False):
            for op, attrs, names, output, drop in self.plan:
                values[output] = operation(op, attrs, *(values[k] for k in names))
                for name in drop:
                    del values[name]
        return values["latent"]
