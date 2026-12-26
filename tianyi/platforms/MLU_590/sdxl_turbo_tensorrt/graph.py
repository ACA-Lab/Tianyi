"""Execute the two CLIP graphs and the SDXL Turbo UNet on MLU."""

from collections import Counter

import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper

DTYPES = {
    1: torch.float32,
    6: torch.int32,
    7: torch.int64,
    9: torch.bool,
    10: torch.float16,
}
OPS = {
    "Add": torch.add,
    "Mul": torch.mul,
    "MatMul": torch.matmul,
    "Where": torch.where,
    "Equal": torch.eq,
    "Sigmoid": torch.sigmoid,
    "Erf": torch.erf,
    "Sin": torch.sin,
    "Cos": torch.cos,
}


def operation(op, attrs, x, *args):
    if op in OPS:
        return OPS[op](x, *args)
    if op == "Cast":
        return x.to(DTYPES[attrs["to"]])
    if op == "Div":
        rounding = None if x.is_floating_point() else "trunc"
        return torch.div(x, args[0], rounding_mode=rounding)
    if op == "Shape":
        return torch.tensor(x.shape, dtype=torch.long, device=x.device)
    if op == "Reshape":
        shape = args[0].tolist()
        if not attrs.get("allowzero"):
            shape = [n or x.size(i) for i, n in enumerate(shape)]
        return x.reshape(shape)
    if op == "Transpose":
        return x.permute(*attrs["perm"])
    if op == "Gather":
        axis = attrs.get("axis", 0) % x.ndim
        index = args[0].long().remainder(x.size(axis))
        result = x.index_select(axis, index.reshape(-1))
        return result.reshape(x.shape[:axis] + index.shape + x.shape[axis + 1 :])
    if op == "Unsqueeze":
        axes = args[0].tolist()
        rank = x.ndim + len(axes)
        for axis in sorted(i % rank for i in axes):
            x = x.unsqueeze(axis)
        return x
    if op == "Slice":
        starts, ends, *options = [arg.tolist() for arg in args]
        axes = options[0] if options else range(len(starts))
        steps = options[1] if len(options) > 1 else [1] * len(starts)
        for lo, hi, axis, step in zip(starts, ends, axes, steps, strict=True):
            bounds = slice(lo, hi, step).indices(x.size(axis))
            x = x.index_select(axis, torch.arange(*bounds, device=x.device))
        return x
    if op == "Concat":
        return torch.cat((x, *args), dim=attrs["axis"])
    if op == "Expand":
        return torch.broadcast_to(x, args[0].tolist())
    if op == "ConstantOfShape":
        value = torch.from_numpy(numpy_helper.to_array(attrs["value"]).copy())
        return torch.full(x.tolist(), value.item(), dtype=value.dtype, device=x.device)
    if op == "Range":
        return torch.arange(
            x.item(), args[0].item(), args[1].item(), dtype=x.dtype, device=x.device
        )
    if op == "Flatten":
        axis = attrs.get("axis", 1) % x.ndim
        return x.reshape(x.shape[:axis].numel(), x.shape[axis:].numel())
    if op == "ArgMax":
        return x.argmax(
            dim=attrs.get("axis", 0), keepdim=bool(attrs.get("keepdims", 1))
        )
    if op == "Softmax":
        return x.softmax(dim=attrs.get("axis", -1))
    if op == "LayerNormalization":
        return F.layer_norm(x, args[0].shape, *args, eps=attrs.get("epsilon", 1e-5))
    if op == "InstanceNormalization":
        return F.instance_norm(
            x, weight=args[0], bias=args[1], eps=attrs.get("epsilon", 1e-5)
        )
    if op == "Gemm":
        weight = args[0]
        if attrs.get("transA"):
            x = x.t()
        if attrs.get("transB"):
            weight = weight.t()
        result = attrs.get("alpha", 1.0) * torch.matmul(x, weight)
        if len(args) > 1:
            result = result + attrs.get("beta", 1.0) * args[1]
        return result
    if op == "Conv":
        return F.conv2d(
            x,
            *args,
            stride=attrs.get("strides", 1),
            padding=attrs.get("pads", [0, 0])[:2],
            dilation=attrs.get("dilations", 1),
            groups=attrs.get("group", 1),
        )
    if op == "Resize":
        if len(args) == 3 and args[2] is not None:
            return F.interpolate(x, size=args[2].tolist()[2:], mode="nearest")
        return F.interpolate(x, scale_factor=args[1].tolist()[2:], mode="nearest")
    raise ValueError(f"Unsupported SDXL Turbo operator {op}")


class Graph:
    def __init__(self, path, *outputs):
        graph = onnx.load(path, load_external_data=False).graph
        self.weights = {}
        for tensor in graph.initializer:
            data = numpy_helper.to_array(tensor, base_dir=str(path.parent))
            self.weights[tensor.name] = torch.from_numpy(data.copy()).to("mlu")
        self.outputs = outputs
        self.nodes = []
        uses = Counter(name for node in graph.node for name in node.input)
        for node in graph.node:
            (output,) = node.output
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            drop = []
            for name in node.input:
                uses[name] -= 1
                if name and not uses[name] and name not in outputs:
                    drop.append(name)
            self.nodes.append((node.op_type, attrs, tuple(node.input), output, drop))

    def __call__(self, **inputs):
        values = {**self.weights, **inputs, "": None}
        for op, attrs, names, output, drop in self.nodes:
            values[output] = operation(op, attrs, *(values[name] for name in names))
            for name in drop:
                del values[name]
        return tuple(values[name] for name in self.outputs)
