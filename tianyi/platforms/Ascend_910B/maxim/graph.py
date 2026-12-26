"""Static NHWC MAXIM ONNX runner. Shape tensors stay on CPU."""

from collections import Counter

import onnx
import torch
import torch.nn.functional as F


def triangle(x, size, scale, translation):
    assert translation.tolist() == [0, 0]
    # TensorFlow widens the triangle kernel when downsampling.
    for axis, n, s in zip((1, 2), size.tolist(), scale.tolist()):
        m = x.shape[axis]
        assert abs(s - n / m) < 1e-6
        if n == m:
            continue
        center = (torch.arange(n) + 0.5) / s - 0.5
        weights = (1 - (center[:, None] - torch.arange(m)).abs() * min(s, 1.0)).clamp(
            min=0
        )
        weights /= weights.sum(1, keepdim=True)
        x = (x.transpose(axis, -1) @ weights.T.contiguous().to(x.device)).transpose(
            axis, -1
        )
    return x


OPS = {
    "Mul": torch.mul,
    "Add": torch.add,
    "Sub": torch.sub,
    "Pow": torch.pow,
    "MatMul": torch.matmul,
    "Tanh": torch.tanh,
    "Relu": torch.relu,
    "Sigmoid": torch.sigmoid,
    "Sqrt": torch.sqrt,
    "Reciprocal": torch.reciprocal,
}


def apply(k, args, a):
    x, *v = args
    if k in OPS:
        return OPS[k](*args)
    if k == "Identity":
        return x
    if k == "Conv" or k == "ConvTranspose":
        assert (
            a["pads"][:2] == a["pads"][2:]
            and a["dilations"] == [1, 1]
            and a.get("group", 1) == 1
        )
        conv = F.conv2d if k == "Conv" else F.conv_transpose2d
        return conv(*args, stride=a["strides"], padding=a["pads"][:2])
    if k == "Div":
        return torch.div(
            *args, rounding_mode=None if x.is_floating_point() else "trunc"
        )
    if k == "ReduceMean":
        return x.mean(a["axes"], keepdim=True)
    if k == "LeakyRelu":
        return F.leaky_relu(x, a["alpha"])
    if k == "Shape":
        return torch.tensor(x.shape)
    if k == "Transpose":
        return x.permute(a["perm"])
    if k == "Gather":
        return x[v[0].long()]
    if k == "Cast":
        return x.to({1: torch.float32, 6: torch.int32, 7: torch.int64}[a["to"]])
    if k == "Split":
        return x.chunk(2, dim=a["axis"])
    if k == "Concat":
        return torch.cat(args, dim=a["axis"])
    if k == "ReduceProd":
        return x.prod(0)
    if k == "Reshape":
        return x.reshape(v[0].tolist())
    if k == "Slice":
        indices = [slice(None)] * x.ndim
        for start, end, axis in zip(*[t.tolist() for t in v]):
            indices[axis] = slice(start, end)
        return x[tuple(indices)]
    if k in ("Unsqueeze", "Squeeze"):
        axis = v[0].item()
        return x.unsqueeze(axis) if k == "Unsqueeze" else x.squeeze(axis)
    if k == "ScaleAndTranslate":
        assert a["antialias"] == 1 and a["kernel_type"] == b"triangle"
        return triangle(*args)
    if k == "Resize":
        assert (
            a["coordinate_transformation_mode"] == b"tf_half_pixel_for_nn"
            and a["nearest_mode"] == b"floor"
        )
        s = v[1].tolist()
        assert s[:2] == [1.0, 1.0] and s[2] == s[3] and s[2] in (0.5, 0.25)
        step = int(1 / s[2])
        return x[:, :, step // 2 :: step, step // 2 :: step]
    raise KeyError(k)


class Maxim:
    def __init__(self, path, device):
        graph = onnx.load(path).graph
        self.input = graph.input[0].name
        self.target = "tf.__operators__.add_395"
        assert self.target in [o.name for o in graph.output]
        self.const = {
            t.name: torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
            for t in graph.initializer
        }
        self.nodes = []
        needed = {self.target}
        for n in reversed(graph.node):
            if needed.intersection(n.output):
                self.nodes.append(
                    (
                        n.op_type,
                        tuple(n.input),
                        tuple(n.output),
                        {
                            a.name: onnx.helper.get_attribute_value(a)
                            for a in n.attribute
                        },
                    )
                )
                needed.update(n.input)
        self.nodes.reverse()
        self.device = device
        self.frozen = False

    def __call__(self, x):
        assert tuple(x.shape) == (1, 256, 256, 3)
        live = {self.input: x}
        remaining = Counter(i for _, ins, _, _ in self.nodes for i in ins)
        operations = []
        for k, ins, outs, a in self.nodes:
            dynamic = k != "Shape" and any(name in live for name in ins)
            if dynamic:
                operations.append((k, ins, outs, a))
                if k in (
                    "Mul",
                    "Add",
                    "Sub",
                    "Conv",
                    "ConvTranspose",
                    "MatMul",
                    "Div",
                    "Pow",
                ):
                    for name in ins:
                        if name in self.const:
                            self.const[name] = self.const[name].to(self.device)
            args = [live[i] if i in live else self.const[i] for i in ins]
            value = apply(k, args, a)
            target = live if dynamic else self.const
            target.update(
                zip(outs, value if isinstance(value, tuple) else (value,), strict=True)
            )
            for i in ins:
                remaining[i] -= 1
                if not remaining[i]:
                    live.pop(i, None)
        if not self.frozen:
            self.nodes = operations
            self.frozen = True
        return live[self.target]
