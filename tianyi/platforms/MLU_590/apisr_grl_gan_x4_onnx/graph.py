"""Run a single-input ONNX image graph with PyTorch operators."""

from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper


def attr(node, name, default=None):
    for item in node.attribute:
        if item.name == name:
            return helper.get_attribute_value(item)
    return default


def text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


UNARY = {
    "Sqrt": torch.sqrt,
    "Abs": torch.abs,
    "Log": torch.log,
    "Exp": torch.exp,
    "Sign": torch.sign,
    "Erf": torch.erf,
    "Sigmoid": torch.sigmoid,
    "Relu": torch.relu,
}
BINARY = {
    "Sub": torch.sub,
    "Add": torch.add,
    "Mul": torch.mul,
    "Div": torch.div,
    "Pow": torch.pow,
}


class OnnxGraph:
    def __init__(self, path: Path, device: torch.device):
        model = onnx.load(str(path), load_external_data=True)
        self.graph = model.graph
        self.device = device
        (image,) = self.graph.input
        self.input_name = image.name
        self.output_names = [item.name for item in self.graph.output]
        self.initializers = {}
        for item in self.graph.initializer:
            value = np.array(numpy_helper.to_array(item), copy=True, order="C")
            self.initializers[item.name] = torch.from_numpy(value).to(device)
        self.uses = Counter()
        for node in self.graph.node:
            for name in node.input:
                if name and name not in self.initializers:
                    self.uses[name] += 1

    def value(self, name, activations):
        if name in activations:
            return activations[name]
        if name in self.initializers:
            return self.initializers[name]
        raise KeyError(f"unknown graph value {name!r}")

    @staticmethod
    def scalar(value):
        return value.detach().cpu().item()

    @staticmethod
    def ints(value):
        return [int(x) for x in value.detach().cpu().reshape(-1).tolist()]

    @staticmethod
    def binary(function, left, right):
        result = function(left, right)
        if left.dim() == 0 and right.dim() == 0 and result.dim() != 0:
            result = result.reshape(())
        return result

    def run_node(self, node, activations):
        op = node.op_type

        def v(index):
            return self.value(node.input[index], activations)

        if op == "Constant":
            value = attr(node, "value")
            if value is None:
                raise RuntimeError("Constant without dense value is unsupported")
            array = np.array(numpy_helper.to_array(value), copy=True, order="C")
            return torch.from_numpy(array).to(self.device)
        if op == "ConstantOfShape":
            shape = self.ints(v(0))
            value = attr(node, "value")
            if value is None:
                array = np.zeros(shape, dtype=np.float32)
            else:
                array = np.full(shape, numpy_helper.to_array(value).reshape(-1)[0])
            return torch.from_numpy(np.ascontiguousarray(array)).to(self.device)
        if op == "Shape":
            return torch.tensor(list(v(0).shape), dtype=torch.int64, device=self.device)
        if op == "Gather":
            data, indices = v(0), v(1).long()
            axis = int(attr(node, "axis", 0))
            if indices.dim() == 0:
                return data.select(axis, int(indices.item()))
            if indices.dim() != 1:
                raise RuntimeError("multi-dimensional Gather indices are unsupported")
            return torch.index_select(data, axis, indices)
        if op == "Mod":
            if bool(attr(node, "fmod", 0)):
                return self.binary(torch.fmod, v(0), v(1))
            return self.binary(torch.remainder, v(0), v(1))
        if op in BINARY:
            return self.binary(BINARY[op], v(0), v(1))
        if op in UNARY:
            return UNARY[op](v(0))
        if op == "LeakyRelu":
            return F.leaky_relu(v(0), float(attr(node, "alpha", 0.01)))
        if op == "Unsqueeze":
            axes = attr(node, "axes")
            if axes is None:
                axes = self.ints(v(1))
            result = v(0)
            for axis in sorted(
                int(x) if int(x) >= 0 else result.dim() + 1 + int(x) for x in axes
            ):
                result = result.unsqueeze(axis)
            return result
        if op == "Concat":
            return torch.cat(
                [self.value(name, activations) for name in node.input],
                dim=int(attr(node, "axis", 0)),
            )
        if op == "Cast":
            mapping = {
                1: torch.float32,
                6: torch.int32,
                7: torch.int64,
                9: torch.bool,
                10: torch.float16,
                11: torch.float64,
                16: torch.bfloat16,
            }
            return v(0).to(mapping[int(attr(node, "to"))])
        if op == "Reshape":
            shape = self.ints(v(1))
            return torch.reshape(v(0), shape)
        if op == "Slice":
            starts = self.ints(v(1))
            ends = self.ints(v(2))
            axes = (
                self.ints(v(3))
                if len(node.input) > 3 and node.input[3]
                else list(range(len(starts)))
            )
            steps = (
                self.ints(v(4))
                if len(node.input) > 4 and node.input[4]
                else [1] * len(starts)
            )
            data = v(0)
            slices = [slice(None)] * data.dim()
            for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
                if step < 0:
                    positions = range(data.shape[axis])[start:end:step]
                    index = torch.tensor(
                        list(positions), dtype=torch.int64, device=self.device
                    )
                    data = torch.index_select(data, axis, index)
                else:
                    slices[axis] = slice(start, end, step)
            return data[tuple(slices)]
        if op == "Transpose":
            return v(0).permute(
                *[int(x) for x in attr(node, "perm", list(reversed(range(v(0).dim()))))]
            )
        if op == "Pad":
            pads = self.ints(v(1))
            rank = v(0).dim()
            pad2 = []
            for axis in reversed(range(rank)):
                pad2.extend([pads[axis], pads[axis + rank]])
            mode = text(attr(node, "mode", "constant"))
            data = v(0)
            if mode == "constant":
                constant = (
                    self.scalar(v(2)) if len(node.input) > 2 and node.input[2] else 0
                )
                return F.pad(data, pad2, mode="constant", value=float(constant))
            if mode == "reflect" and data.dim() == 4:
                for axis in reversed(range(rank)):
                    before, after = pads[axis], pads[axis + rank]
                    if before == 0 and after == 0:
                        continue
                    if axis < 2:
                        raise RuntimeError("reflect padding of N/C is unsupported")
                    if axis == 3:
                        data = F.pad(data, (before, after, 0, 0), mode="reflect")
                    else:
                        data = F.pad(data, (0, 0, before, after), mode="reflect")
                return data
            return F.pad(data, pad2, mode=mode)
        if op == "Conv":
            data, weight = v(0), v(1)
            bias = v(2) if len(node.input) > 2 and node.input[2] else None
            pads = [int(x) for x in attr(node, "pads", [0] * 4)]
            if any(pads):
                data = F.pad(data, (pads[1], pads[3], pads[0], pads[2]))
            return F.conv2d(
                data,
                weight,
                bias,
                stride=tuple(int(x) for x in attr(node, "strides", [1, 1])),
                padding=0,
                dilation=tuple(int(x) for x in attr(node, "dilations", [1, 1])),
                groups=int(attr(node, "group", 1)),
            )
        if op == "AveragePool":
            pads = [int(x) for x in attr(node, "pads", [0, 0, 0, 0])]
            if pads[0] != pads[2] or pads[1] != pads[3]:
                raise RuntimeError("asymmetric AveragePool padding is unsupported")
            return F.avg_pool2d(
                v(0),
                kernel_size=tuple(int(x) for x in attr(node, "kernel_shape")),
                stride=tuple(int(x) for x in attr(node, "strides", [1, 1])),
                padding=(pads[0], pads[1]),
                ceil_mode=bool(attr(node, "ceil_mode", 0)),
                count_include_pad=bool(attr(node, "count_include_pad", 0)),
            )
        if op == "ReduceMean":
            axes = attr(node, "axes")
            if axes is None and len(node.input) > 1:
                axes = self.ints(v(1))
            return torch.mean(
                v(0),
                dim=tuple(int(x) for x in axes),
                keepdim=bool(attr(node, "keepdims", 1)),
            )
        if op == "ReduceSum":
            axes = attr(node, "axes")
            if axes is None and len(node.input) > 1:
                axes = self.ints(v(1))
            return torch.sum(
                v(0),
                dim=tuple(int(x) for x in axes),
                keepdim=bool(attr(node, "keepdims", 1)),
            )
        if op == "Expand":
            return torch.broadcast_to(v(0), tuple(self.ints(v(1))))
        if op == "Equal":
            return torch.eq(v(0), v(1))
        if op == "Not":
            return torch.logical_not(v(0))
        if op == "Where":
            return torch.where(v(0).bool(), v(1), v(2))
        if op == "MatMul":
            return torch.matmul(v(0), v(1))
        if op == "Softmax":
            return torch.softmax(v(0), dim=int(attr(node, "axis", -1)))
        if op == "Split":
            sizes = attr(node, "split")
            if sizes is None:
                raise RuntimeError("Split without explicit sizes is unsupported")
            return torch.split(
                v(0), [int(x) for x in sizes], dim=int(attr(node, "axis", 0))
            )
        if op == "Clip":
            minimum = (
                self.scalar(v(1)) if len(node.input) > 1 and node.input[1] else None
            )
            maximum = (
                self.scalar(v(2)) if len(node.input) > 2 and node.input[2] else None
            )
            return torch.clamp(v(0), min=minimum, max=maximum)
        if op == "Range":
            return torch.arange(
                self.scalar(v(0)),
                self.scalar(v(1)),
                self.scalar(v(2)),
                device=self.device,
            )
        if op == "ScatterND":
            data, indices, updates = v(0), v(1).long(), v(2)
            if indices.dim() < 1 or indices.shape[-1] > data.dim():
                raise RuntimeError("invalid ScatterND indices")
            k = int(indices.shape[-1])
            flat_indices = indices.reshape(-1, k)
            stride = 1
            strides = [0] * k
            for axis in range(k - 1, -1, -1):
                strides[axis] = stride
                stride *= int(data.shape[axis])
            linear = sum(flat_indices[:, axis] * strides[axis] for axis in range(k))
            flat = data.reshape(-1).clone()
            flat.index_copy_(0, linear, updates.reshape(-1))
            return flat.reshape(data.shape)
        if op == "Resize":
            data = v(0)
            if len(node.input) < 3 or not node.input[2]:
                raise ValueError("APISR Resize requires scales")
            factors = v(2).detach().cpu().tolist()
            mode = text(attr(node, "mode", "nearest"))
            if mode == "nearest":
                return F.interpolate(
                    data, scale_factor=tuple(factors[-2:]), mode="nearest"
                )
            return F.interpolate(
                data, scale_factor=tuple(factors[-2:]), mode=mode, align_corners=False
            )
        if op == "GlobalAveragePool":
            return F.adaptive_avg_pool2d(v(0), output_size=(1, 1))
        if op == "DepthToSpace":
            data = v(0)
            batch, channels, height, width = data.shape
            block = int(attr(node, "blocksize"))
            out_channels = channels // (block * block)
            mode = text(attr(node, "mode", "DCR"))
            if mode == "DCR":
                rearranged = data.reshape(
                    batch, block, block, out_channels, height, width
                )
                rearranged = rearranged.permute(0, 3, 4, 1, 5, 2)
            elif mode == "CRD":
                rearranged = data.reshape(
                    batch, out_channels, block, block, height, width
                )
                rearranged = rearranged.permute(0, 1, 4, 2, 5, 3)
            else:
                raise ValueError(f"Unknown DepthToSpace mode {mode}")
            return rearranged.reshape(
                batch, out_channels, height * block, width * block
            )
        raise RuntimeError(f"unsupported ONNX operator {op}")

    def __call__(self, image: torch.Tensor):
        activations = {self.input_name: image}
        uses = self.uses.copy()
        for node in self.graph.node:
            try:
                output = self.run_node(node, activations)
            except Exception as exc:
                shapes = {
                    name: list(self.value(name, activations).shape)
                    for name in node.input
                    if name and (name in activations or name in self.initializers)
                }
                raise RuntimeError(
                    f"node={node.name!r} op={node.op_type} inputs={list(node.input)} shapes={shapes}"
                ) from exc
            outputs = list(output) if isinstance(output, tuple) else [output]
            if len(outputs) != len(node.output):
                raise RuntimeError(f"node {node.name}: unexpected outputs")
            for name, value in zip(node.output, outputs):
                activations[name] = value
            for name in node.input:
                if name and name not in self.initializers and name in uses:
                    uses[name] -= 1
                    if uses[name] == 0 and name not in self.output_names:
                        activations.pop(name, None)
        return activations[self.output_names[0]]
