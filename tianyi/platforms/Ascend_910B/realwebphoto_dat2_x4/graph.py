"""Torch executor for 64 × 64 patches in the DAT2 and APISR graphs."""

from collections import Counter

import onnx
import torch
import torch.nn.functional as F

from .fold import fold


def apply(op, x, a):
    v = x[0]
    if op == "Conv":
        return F.conv2d(
            *x,
            stride=a["strides"],
            padding=a["pads"][:2],
            dilation=a["dilations"],
            groups=a["group"],
        )
    if op == "Gemm":
        assert a["alpha"] == a["beta"] == 1 and not a["transA"] and not a["transB"]
        return torch.addmm(x[2], v, x[1])
    if op == "LayerNormalization":
        assert a["axis"] == -1
        return F.layer_norm(v, (v.shape[-1],), x[1], x[2], a["epsilon"])
    if op == "MatMul":
        return torch.matmul(*x)
    if op == "Add":
        return v + x[1]
    if op == "Sub":
        return v - x[1]
    if op == "Mul":
        return v * x[1]
    if op == "Div":
        return v / x[1]
    if op == "Pow":
        return v ** x[1]
    if op == "Erf":
        return v.erf()
    if op == "Abs":
        return v.abs()
    if op == "LeakyRelu":
        return F.leaky_relu(v, a["alpha"])
    if op == "Sigmoid":
        return v.sigmoid()
    if op == "Softmax":
        return v.softmax(a["axis"])
    if op == "ReduceSum":
        axes = x[1] if len(x) > 1 else a["axes"]
        return v.sum(tuple(axes), keepdim=bool(a["keepdims"]))
    if op == "ReduceMean":
        return v.mean(tuple(a["axes"]), keepdim=bool(a["keepdims"]))
    if op == "Sqrt":
        return v.sqrt()
    if op == "AveragePool":
        assert not any(a["pads"]) and not a["ceil_mode"]
        return F.avg_pool2d(v, a["kernel_shape"], a["strides"])
    if op == "Split":
        return v.split(a["split"], dim=a["axis"])
    if op == "Resize":
        assert a["mode"] == b"nearest" and a["nearest_mode"] == b"floor"
        assert a["coordinate_transformation_mode"] == b"asymmetric" and x[2] == [
            1,
            1,
            2,
            2,
        ]
        return F.interpolate(v, scale_factor=2, mode="nearest")
    if op == "GlobalAveragePool":
        return v.mean((-2, -1), keepdim=True)
    if op == "Clip":
        return v.clamp(x[1], x[2])
    if op == "Pad":
        assert not any(x[1])
        return v
    if op == "Slice":
        slices = [slice(None)] * v.ndim
        for start, end, axis, step in zip(
            x[1], x[2], x[3], x[4] if len(x) > 4 else [1] * len(x[1])
        ):
            slices[axis] = slice(start, end, step)
        return v[tuple(slices)]
    if op == "Expand":
        return v.expand(x[1])
    if op == "Reshape":
        return v.reshape(x[1])
    if op == "Transpose":
        return v.permute(a["perm"])
    if op == "Gather":
        return v.select(a["axis"], x[1])
    if op == "Concat":
        return torch.cat(x, dim=a["axis"])
    if op == "DepthToSpace":
        assert a["mode"] == b"CRD"
        return F.pixel_shuffle(v, a["blocksize"])
    raise ValueError(op)


class Graph:
    def __init__(self, path, device):
        g = fold(path)
        self.constants = {"": None}
        scales = {node.input[2] for node in g.node if node.op_type == "Resize"}
        for t in g.initializer:
            value = onnx.numpy_helper.to_array(t)
            self.constants[t.name] = (
                value.tolist()
                if t.name in scales or value.dtype.kind in "iu" or value.ndim == 0
                else torch.from_numpy(value.copy()).to(device)
            )
        remaining = Counter(i for n in g.node for i in n.input)
        self.steps = []
        for n in g.node:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            release = []
            for key in n.input:
                remaining[key] -= 1
                if not remaining[key] and key not in self.constants:
                    release.append(key)
            self.steps.append(
                (n.op_type, tuple(n.input), attrs, tuple(n.output), release)
            )
        self.src = g.input[0].name
        self.dst = g.output[0].name

    def __call__(self, image):
        if tuple(image.shape) != (1, 3, 64, 64):
            raise ValueError("The graph requires a 64 × 64 RGB input")
        values = self.constants.copy()
        values[self.src] = image
        for op, keys, attrs, outputs, release in self.steps:
            result = apply(op, [values[k] for k in keys], attrs)
            if len(outputs) == 1:
                values[outputs[0]] = result
            else:
                values.update(zip(outputs, result, strict=True))
            for k in release:
                del values[k]
        return values[self.dst]
