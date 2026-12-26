"""Run the buffalo_l detection and recognition graphs on C500."""

import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from photomaker import FaceAnalysis2


def convolution(x, weight, bias, attrs, detector):
    top, left, bottom, right = attrs.get("pads", (0, 0, 0, 0))
    if top or left or bottom or right:
        x = F.pad(x, (left, right, top, bottom))
    stride = attrs.get("strides", (1, 1))
    dilation = attrs.get("dilations", (1, 1))
    if not detector:
        return F.conv2d(
            x, weight, bias, stride, dilation=dilation, groups=attrs.get("group", 1)
        )

    # Keep the same channel order at every SCRFD resolution.
    kernel = weight.shape[2:]
    patches = F.unfold(x, kernel, dilation=dilation, stride=stride)[0]
    filters = weight.flatten(1)
    result = sum(
        w.contiguous() @ cols
        for w, cols in zip(filters.split(512, 1), patches.split(512))
    )
    if bias is not None:
        result = result + bias[:, None]
    shape = [
        (n - d * (k - 1) - 1) // s + 1
        for n, d, k, s in zip(x.shape[2:], dilation, kernel, stride)
    ]
    return result.reshape(1, -1, *shape)


def evaluate(op, attrs, inputs, detector):
    x, *args = inputs
    if op == "Conv":
        return convolution(
            x, args[0], args[1] if len(args) > 1 else None, attrs, detector
        )
    if op == "BatchNormalization":
        scale, bias, mean, var = args
        return F.batch_norm(x, mean, var, scale, bias, eps=attrs.get("epsilon", 1e-5))
    if op == "PRelu":
        return torch.where(x < 0, x * args[0], x)
    if op == "Gemm":
        weight, bias = args
        return x @ (weight.T if attrs["transB"] else weight) + bias
    if op == "Relu":
        return x.relu()
    if op == "Sigmoid":
        return x.sigmoid()
    if op == "Add":
        return x + args[0]
    if op == "Mul":
        return x * args[0]
    if op == "Transpose":
        return x.permute(attrs["perm"])
    if op == "Reshape":
        return x.reshape(args[0].tolist())
    if op == "Flatten":
        return x.flatten(1)
    if op == "Shape":
        return torch.tensor(x.shape, device=x.device)
    if op == "Gather":
        return x[args[0]]
    if op == "Unsqueeze":
        return x.unsqueeze(attrs["axes"][0])
    if op == "Slice":
        starts, ends, axes = args[:3]
        slices = [slice(None)] * x.ndim
        for axis, start, end in zip(axes.tolist(), starts.tolist(), ends.tolist()):
            slices[axis] = slice(start, end)
        return x[tuple(slices)]
    if op == "Concat":
        return torch.cat(inputs, attrs["axis"])
    if op == "Resize":
        return F.interpolate(x, size=args[-1].tolist()[2:], mode="nearest")
    if op in ("AveragePool", "MaxPool"):
        top, left, bottom, right = attrs["pads"]
        average = op == "AveragePool"
        x = F.pad(x, (left, right, top, bottom), value=0 if average else -float("inf"))
        pool = F.avg_pool2d if average else F.max_pool2d
        return pool(
            x,
            attrs["kernel_shape"],
            attrs["strides"],
            ceil_mode=bool(attrs.get("ceil_mode", 0)),
        )
    raise ValueError(f"Unsupported buffalo_l operation {op}")


class FaceSession:
    def __init__(self, path, detector):
        graph = onnx.load(path).graph
        self.detector = detector
        self.weights = {
            v.name: torch.from_numpy(numpy_helper.to_array(v).copy()).cuda()
            for v in graph.initializer
        }
        self.nodes = [
            (
                n.op_type,
                {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute},
                n.input,
                n.output[0],
            )
            for n in graph.node
        ]

    def run(self, outputs, feed):
        values = self.weights.copy()
        values.update({k: torch.from_numpy(v).cuda() for k, v in feed.items()})
        for op, attrs, keys, out in self.nodes:
            inputs = [values[k] for k in keys if k]
            values[out] = evaluate(op, attrs, inputs, self.detector)
        return [values[k].cpu().numpy() for k in outputs]


class FaceAnalysis(FaceAnalysis2):
    def __init__(self, **kwargs):
        super().__init__(**{**kwargs, "providers": ["CPUExecutionProvider"]})
        for role, model in self.models.items():
            model.session = FaceSession(model.model_file, role == "detection")

    def get(self, *args, **kwargs):
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("high")
            return super().get(*args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(precision)
