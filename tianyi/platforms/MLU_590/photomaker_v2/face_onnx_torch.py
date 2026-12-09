"""Run the ONNX-11 operations used by SCRFD and ArcFace on MLU."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper

_SUPPORTED = {
    "Add",
    "AveragePool",
    "BatchNormalization",
    "Concat",
    "Conv",
    "Flatten",
    "Gather",
    "Gemm",
    "MaxPool",
    "Mul",
    "PRelu",
    "Relu",
    "Reshape",
    "Resize",
    "Shape",
    "Sigmoid",
    "Slice",
    "Transpose",
    "Unsqueeze",
}
_FLOAT_OPS = _SUPPORTED - {
    "Shape",
    "Gather",
    "Slice",
    "Unsqueeze",
    "Concat",
    "Reshape",
    "Transpose",
    "Flatten",
}


def _bytes(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _attrs(node):
    return {a.name: _bytes(helper.get_attribute_value(a)) for a in node.attribute}


class OnnxTorchGraph:
    def __init__(self, path: Path, device: str, strict_mlu: bool = True):
        self.path = Path(path)
        self.device = torch.device(device)
        self.strict_mlu = bool(strict_mlu)
        model = onnx.load(str(self.path), load_external_data=False)
        if any(
            i.data_location == onnx.TensorProto.EXTERNAL
            for i in model.graph.initializer
        ):
            raise RuntimeError(f"external initializer is not allowed: {self.path}")
        if [x.version for x in model.opset_import] != [11]:
            raise RuntimeError(
                f"unexpected opset for {self.path}: {[x.version for x in model.opset_import]}"
            )
        self.graph = model.graph
        self.input_names = [i.name for i in self.graph.input]
        self.output_names = [o.name for o in self.graph.output]
        self.nodes = list(self.graph.node)
        self.initializers_np = {}
        for item in self.graph.initializer:
            arr = numpy_helper.to_array(item)
            if len(item.dims) == 0:
                arr = np.asarray(arr).reshape(())
            self.initializers_np[item.name] = arr
        self.initializers = {}
        for name, array in self.initializers_np.items():
            value = array if array.flags.c_contiguous else np.ascontiguousarray(array)
            if not value.flags.writeable:
                value = value.copy()
            self.initializers[name] = torch.from_numpy(value).to(self.device)
        self.operator_counts = Counter(n.op_type for n in self.nodes)
        unsupported = set(self.operator_counts) - _SUPPORTED
        if unsupported:
            raise RuntimeError(
                f"unsupported ONNX operators in {self.path}: {sorted(unsupported)}"
            )
        if len(self.input_names) != 1:
            raise RuntimeError(f"expected one graph input: {self.input_names}")
        if not any(v.dtype == np.float32 for v in self.initializers_np.values()):
            raise RuntimeError(f"no FLOAT32 initializer in {self.path}")
        if any(
            v.dtype not in (np.float32, np.int64) for v in self.initializers_np.values()
        ):
            raise RuntimeError(f"unexpected initializer dtype in {self.path}")
        self._validate_attributes()

    def _validate_attributes(self):
        for i, node in enumerate(self.nodes):
            attrs = _attrs(node)
            if node.op_type == "Resize":
                if _bytes(attrs.get("mode")) != "nearest":
                    raise RuntimeError(f"Resize_{i}: only nearest is supported")
                if _bytes(attrs.get("coordinate_transformation_mode")) != "asymmetric":
                    raise RuntimeError(f"Resize_{i}: only asymmetric is supported")
                if _bytes(attrs.get("nearest_mode")) != "floor":
                    raise RuntimeError(f"Resize_{i}: only floor is supported")
            if node.op_type == "Slice" and len(node.input) > 4 and node.input[4]:
                steps = self.initializers_np[node.input[4]].reshape(-1).tolist()
                if any(int(v) != 1 for v in steps):
                    raise RuntimeError(f"Slice_{i}: only unit steps are supported")
            if node.op_type in ("AveragePool", "MaxPool") and any(
                int(v) for v in attrs.get("pads", [0, 0, 0, 0])
            ):
                if bool(attrs.get("count_include_pad", 0)) != (
                    node.op_type == "AveragePool"
                ):
                    raise RuntimeError(
                        f"{node.op_type}_{i}: unsupported padded count_include_pad"
                    )

    def _value(self, name, activations):
        if name in activations:
            return activations[name]
        if name in self.initializers:
            return self.initializers[name]
        raise KeyError(f"unknown graph value {name!r}")

    def _check_float(self, tensor, label):
        if (
            self.strict_mlu
            and torch.is_floating_point(tensor)
            and tensor.device.type != "mlu"
        ):
            raise RuntimeError(f"learned tensor left MLU at {label}: {tensor.device}")

    def _conv(self, node, a):
        x = self._value(node.input[0], a)
        w = self._value(node.input[1], a)
        b = (
            self._value(node.input[2], a)
            if len(node.input) > 2 and node.input[2]
            else None
        )
        attrs = _attrs(node)
        pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
        if any(pads):
            x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
        return F.conv2d(
            x,
            w,
            b,
            stride=tuple(int(v) for v in attrs.get("strides", [1, 1])),
            padding=0,
            dilation=tuple(int(v) for v in attrs.get("dilations", [1, 1])),
            groups=int(attrs.get("group", 1)),
        )

    def _pool(self, node, a, average):
        x = self._value(node.input[0], a)
        attrs = _attrs(node)
        k = [int(v) for v in attrs["kernel_shape"]]
        s = [int(v) for v in attrs.get("strides", [1, 1])]
        pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
        if any(pads):
            if average:
                x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]), value=0.0)
            else:
                x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]), value=-float("inf"))
        fn = F.avg_pool2d if average else F.max_pool2d
        kwargs = {
            "kernel_size": tuple(k),
            "stride": tuple(s),
            "padding": 0,
            "ceil_mode": bool(int(attrs.get("ceil_mode", 0))),
        }
        if average:
            kwargs["count_include_pad"] = True
        return fn(x, **kwargs)

    def _resize(self, node, a):
        x = self._value(node.input[0], a)
        if len(x.shape) != 4:
            raise RuntimeError("Resize input must be 4D")
        sizes = None
        if len(node.input) > 3 and node.input[3]:
            sizes_t = self._value(node.input[3], a)
            if sizes_t.numel():
                sizes = [int(v) for v in sizes_t.detach().cpu().reshape(-1).tolist()]
        if sizes is None:
            scales = None
            if len(node.input) > 2 and node.input[2]:
                scales_t = self._value(node.input[2], a)
                if scales_t.numel():
                    scales = [
                        float(v) for v in scales_t.detach().cpu().reshape(-1).tolist()
                    ]
            if scales is None:
                raise RuntimeError("Resize needs sizes or scales")
            if (
                len(scales) != 4
                or abs(scales[0] - 1.0) > 1e-7
                or abs(scales[1] - 1.0) > 1e-7
            ):
                raise RuntimeError(f"unexpected Resize scales: {scales}")
            out = (
                int(np.floor(x.shape[2] * scales[2])),
                int(np.floor(x.shape[3] * scales[3])),
            )
        else:
            if len(sizes) != 4 or sizes[0] != 1 or sizes[1] != int(x.shape[1]):
                raise RuntimeError(f"unexpected Resize sizes: {sizes}")
            out = (sizes[2], sizes[3])
        return F.interpolate(x, size=out, mode="nearest")

    def _slice(self, node, a):
        x = self._value(node.input[0], a)
        starts = [
            int(v)
            for v in self._value(node.input[1], a).detach().cpu().reshape(-1).tolist()
        ]
        ends = [
            int(v)
            for v in self._value(node.input[2], a).detach().cpu().reshape(-1).tolist()
        ]
        axes = (
            [
                int(v)
                for v in self._value(node.input[3], a)
                .detach()
                .cpu()
                .reshape(-1)
                .tolist()
            ]
            if len(node.input) > 3 and node.input[3]
            else list(range(len(starts)))
        )
        steps = (
            [
                int(v)
                for v in self._value(node.input[4], a)
                .detach()
                .cpu()
                .reshape(-1)
                .tolist()
            ]
            if len(node.input) > 4 and node.input[4]
            else [1] * len(starts)
        )
        if (
            len(axes) != len(starts)
            or len(ends) != len(starts)
            or len(steps) != len(starts)
        ):
            raise RuntimeError("Slice input arity mismatch")
        sl = [slice(None)] * x.dim()
        for start, end, axis, step in zip(starts, ends, axes, steps):
            axis = axis + x.dim() if axis < 0 else axis
            sl[axis] = slice(start, end, step)
        return x[tuple(sl)]

    def _gather(self, node, a):
        x = self._value(node.input[0], a)
        idx = self._value(node.input[1], a)
        axis = int(_attrs(node).get("axis", 0))
        axis = axis + x.dim() if axis < 0 else axis
        flat = idx.reshape(-1)
        out = torch.index_select(x, axis, flat)
        return out.reshape(tuple(idx.shape) + tuple(x.shape[axis + 1 :]))

    def _reshape(self, node, a):
        x = self._value(node.input[0], a)
        if len(node.input) > 1:
            shape = [
                int(v)
                for v in self._value(node.input[1], a)
                .detach()
                .cpu()
                .reshape(-1)
                .tolist()
            ]
        else:
            shape = [int(v) for v in _attrs(node)["shape"]]
        return x.reshape(shape)

    def _gemm(self, node, a):
        x = self._value(node.input[0], a)
        w = self._value(node.input[1], a)
        b = (
            self._value(node.input[2], a)
            if len(node.input) > 2 and node.input[2]
            else None
        )
        attrs = _attrs(node)
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        if int(attrs.get("transA", 0)):
            x = x.t()
        if int(attrs.get("transB", 0)):
            w = w.t()
        out = alpha * torch.matmul(x, w)
        if b is not None:
            out = out + beta * b
        return out

    def _run_node(self, node, a):
        op = node.op_type
        attrs = _attrs(node)
        if op == "Conv":
            return self._conv(node, a)
        if op == "BatchNormalization":
            x = self._value(node.input[0], a)
            scale = self._value(node.input[1], a)
            bias = self._value(node.input[2], a)
            mean = self._value(node.input[3], a)
            var = self._value(node.input[4], a)
            return F.batch_norm(
                x,
                mean,
                var,
                scale,
                bias,
                training=False,
                momentum=float(attrs.get("momentum", 0.9)),
                eps=float(attrs.get("epsilon", 1e-5)),
            )
        if op == "PRelu":
            x = self._value(node.input[0], a)
            slope = self._value(node.input[1], a)
            return torch.where(x < 0, x * slope, x)
        if op == "Gemm":
            return self._gemm(node, a)
        if op == "Add":
            return self._value(node.input[0], a) + self._value(node.input[1], a)
        if op == "Mul":
            return self._value(node.input[0], a) * self._value(node.input[1], a)
        if op == "Sub":
            return self._value(node.input[0], a) - self._value(node.input[1], a)
        if op == "Concat":
            values = [self._value(n, a) for n in node.input]
            if len({v.dim() for v in values}) != 1:
                raise RuntimeError(
                    f"Concat {node.name} rank mismatch: {[tuple(v.shape) for v in values]}"
                )
            return torch.cat(values, dim=int(attrs["axis"]))
        if op == "Resize":
            return self._resize(node, a)
        if op == "AveragePool":
            return self._pool(node, a, True)
        if op == "MaxPool":
            return self._pool(node, a, False)
        if op == "Relu":
            return F.relu(self._value(node.input[0], a))
        if op == "Sigmoid":
            return torch.sigmoid(self._value(node.input[0], a))
        if op == "Shape":
            x = self._value(node.input[0], a)
            return torch.tensor(list(x.shape), dtype=torch.int64, device=x.device)
        if op == "Slice":
            return self._slice(node, a)
        if op == "Gather":
            return self._gather(node, a)
        if op == "Unsqueeze":
            x = self._value(node.input[0], a)
            for axis in sorted(int(v) for v in attrs["axes"]):
                x = torch.unsqueeze(x, axis)
            return x
        if op == "Transpose":
            x = self._value(node.input[0], a)
            return x.permute(
                tuple(int(v) for v in attrs.get("perm", list(reversed(range(x.dim())))))
            ).contiguous()
        if op == "Reshape":
            return self._reshape(node, a)
        if op == "Flatten":
            x = self._value(node.input[0], a)
            return x.flatten(int(attrs.get("axis", 1)))
        raise RuntimeError(f"unsupported operator: {op}")

    def __call__(self, tensor):
        tensor = tensor.to(self.device)
        self._check_float(tensor, "graph input")
        activations = {self.input_names[0]: tensor}
        for index, node in enumerate(self.nodes):
            output = self._run_node(node, activations)
            self._check_float(output, f"node {index} {node.op_type} {node.name}")
            if len(node.output) != 1:
                raise RuntimeError(f"node {index} has {len(node.output)} outputs")
            activations[node.output[0]] = output
        if self.device.type == "mlu":
            torch.mlu.synchronize()
        return [activations[name] for name in self.output_names]
