"""Execute the frozen LaMa ONNX graph with native PyTorch operators on MLU."""

import hashlib
import math
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper

EXPECTED_SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
ONNX_FLOAT = onnx.TensorProto.FLOAT
ONNX_INT64 = onnx.TensorProto.INT64
INT64_MIN = -(2**63) + 1
INT64_MAX = 2**63 - 1


def numpy_to_torch(array, device=None):
    """Convert without turning ONNX 0-D tensors into shape-[1] tensors."""
    array = np.asarray(array)
    if array.dtype == np.float32:
        dtype = torch.float32
    elif array.dtype == np.int64:
        dtype = torch.int64
    else:
        raise RuntimeError(f"unsupported tensor dtype: {array.dtype}")
    if array.ndim == 0:
        return torch.tensor(array.item(), dtype=dtype, device=device)
    return torch.from_numpy(np.ascontiguousarray(array)).to(dtype=dtype, device=device)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bytes(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _attrs(node):
    return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}


def _list(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        value = value.reshape(-1).tolist()
    elif not isinstance(value, (list, tuple)):
        value = [value]
    return [int(item) for item in value]


def _scalar(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise RuntimeError(f"expected scalar tensor, got {tuple(value.shape)}")
        return value.detach().cpu().reshape(()).item()
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise RuntimeError(f"expected scalar array, got {value.shape}")
        return value.reshape(()).item()
    return value.item() if isinstance(value, np.generic) else value


def _slice_indices(size, start, end, step):
    start, end, step = int(start), int(end), int(step)
    if step == 0:
        raise RuntimeError("Slice step cannot be zero")
    if step > 0:
        if start <= INT64_MIN:
            start = 0
        elif start < 0:
            start += size
        if end >= INT64_MAX:
            end = size
        elif end < 0:
            end += size
        start = min(max(start, 0), size)
        end = min(max(end, 0), size)
    else:
        if start >= INT64_MAX:
            start = size - 1
        elif start < 0:
            start += size
        if end <= INT64_MIN:
            end = -1
        elif end < 0:
            end += size
        start = min(max(start, 0), size - 1)
        end = min(max(end, -1), size - 1)
    return list(range(start, end, step))


def _reflect_pad(value, pads, rank):
    values = _list(pads)
    if len(values) != rank * 2:
        raise RuntimeError(f"Pad expects {rank * 2} values, got {values}")
    result = value
    for axis in range(rank):
        before, after = int(values[axis]), int(values[rank + axis])
        size = int(result.shape[axis])
        if before < 0 or after < 0 or before >= size or after >= size:
            raise RuntimeError(
                f"reflect Pad bounds invalid on axis {axis}: {before}, {after}, {size}"
            )
        if not before and not after:
            continue
        pieces = []
        if before:
            pieces.append(
                torch.arange(before, 0, -1, device=result.device, dtype=torch.int64)
            )
        pieces.append(torch.arange(size, device=result.device, dtype=torch.int64))
        if after:
            pieces.append(
                torch.arange(
                    size - 2,
                    size - 2 - after,
                    -1,
                    device=result.device,
                    dtype=torch.int64,
                )
            )
        result = torch.index_select(result, axis, torch.cat(pieces))
    return result


def execute_operator(op, inputs, attrs, float_device):
    """Execute one supported ONNX node on already-bound torch tensors."""
    if op == "Conv":
        x, weight = inputs[0], inputs[1]
        bias = inputs[2] if len(inputs) > 2 else None
        pads = _list(attrs.get("pads", [0, 0, 0, 0]))
        if any(pads):
            x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
        return F.conv2d(
            x,
            weight,
            bias,
            stride=tuple(_list(attrs.get("strides", [1, 1]))),
            padding=0,
            dilation=tuple(_list(attrs.get("dilations", [1, 1]))),
            groups=int(attrs.get("group", 1)),
        )
    if op == "ConvTranspose":
        x, weight = inputs[0], inputs[1]
        bias = inputs[2] if len(inputs) > 2 else None
        pads = _list(attrs.get("pads", [0, 0, 0, 0]))
        out_pad = _list(attrs.get("output_padding", [0, 0]))
        # ONNX pads are [top, left, bottom, right]; torch uses symmetric pad.
        if pads[0] != pads[2] or pads[1] != pads[3]:
            raise RuntimeError(f"asymmetric ConvTranspose pads unsupported: {pads}")
        return F.conv_transpose2d(
            x,
            weight,
            bias,
            stride=tuple(_list(attrs.get("strides", [1, 1]))),
            padding=(pads[0], pads[1]),
            output_padding=tuple(out_pad),
            groups=int(attrs.get("group", 1)),
            dilation=tuple(_list(attrs.get("dilations", [1, 1]))),
        )
    if op == "BatchNormalization":
        if int(attrs.get("training_mode", 0)) != 0:
            raise RuntimeError("training-mode BatchNormalization is unsupported")
        x, scale, bias, mean, var = inputs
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
    if op == "Add":
        return inputs[0] + inputs[1]
    if op == "Sub":
        return inputs[0] - inputs[1]
    if op == "Mul":
        return inputs[0] * inputs[1]
    if op == "Div":
        left, right = inputs
        if left.dtype != right.dtype:
            raise RuntimeError(f"Div dtype mismatch: {left.dtype} vs {right.dtype}")
        if torch.is_floating_point(left):
            return left / right
        return torch.div(left, right, rounding_mode="trunc")
    if op == "Concat":
        if len({value.dim() for value in inputs}) != 1:
            raise RuntimeError("Concat rank mismatch")
        if len({(value.device.type, str(value.dtype)) for value in inputs}) != 1:
            raise RuntimeError("Concat device/dtype mismatch")
        return torch.cat(inputs, dim=int(attrs["axis"]))
    if op == "Cos":
        return torch.cos(inputs[0])
    if op == "Sin":
        return torch.sin(inputs[0])
    if op == "Sqrt":
        return torch.sqrt(inputs[0])
    if op == "Neg":
        return -inputs[0]
    if op == "Relu":
        return F.relu(inputs[0])
    if op == "Sigmoid":
        return torch.sigmoid(inputs[0])
    if op == "Clip":
        value = inputs[0]
        if len(inputs) > 1:
            value = torch.maximum(value, inputs[1])
        if len(inputs) > 2:
            value = torch.minimum(value, inputs[2])
        return value
    if op == "Pad":
        mode = _bytes(attrs.get("mode", b"constant"))
        if mode != "reflect":
            raise RuntimeError(f"unsupported Pad mode: {mode}")
        return _reflect_pad(inputs[0], inputs[1], inputs[0].dim())
    if op == "Shape":
        return torch.tensor(list(inputs[0].shape), dtype=torch.int64)
    if op == "Range":
        start, limit, delta = (_scalar(item) for item in inputs)
        if (
            isinstance(start, float)
            or isinstance(limit, float)
            or isinstance(delta, float)
        ):
            return torch.arange(
                start, limit, delta, dtype=torch.float32, device=inputs[0].device
            )
        return torch.arange(int(start), int(limit), int(delta), dtype=torch.int64)
    if op == "Gather":
        data, indices = inputs[0], inputs[1]
        axis = int(attrs.get("axis", 0))
        axis = axis + data.dim() if axis < 0 else axis
        flat = indices.reshape(-1).to(device=data.device, dtype=torch.int64)
        return torch.index_select(data, axis, flat).reshape(
            tuple(data.shape[:axis])
            + tuple(indices.shape)
            + tuple(data.shape[axis + 1 :])
        )
    if op == "Slice":
        data = inputs[0]
        starts = _list(inputs[1])
        ends = _list(inputs[2])
        axes = _list(inputs[3]) if len(inputs) > 3 else list(range(len(starts)))
        steps = _list(inputs[4]) if len(inputs) > 4 else [1] * len(starts)
        if not (len(starts) == len(ends) == len(axes) == len(steps)):
            raise RuntimeError("Slice input arity mismatch")
        result = data
        for start, end, axis, step in zip(starts, ends, axes, steps):
            axis = axis + result.dim() if axis < 0 else axis
            indices = torch.tensor(
                _slice_indices(int(result.shape[axis]), start, end, step),
                dtype=torch.int64,
                device=result.device,
            )
            result = torch.index_select(result, axis, indices)
        return result
    if op == "Unsqueeze":
        data = inputs[0]
        axes = _list(inputs[1])
        for axis in sorted(
            axis + data.dim() + len(axes) if axis < 0 else axis for axis in axes
        ):
            data = torch.unsqueeze(data, axis)
        return data
    if op == "Squeeze":
        data = inputs[0]
        if len(inputs) == 1:
            return torch.squeeze(data)
        axes = _list(inputs[1])
        axes = tuple(axis + data.dim() if axis < 0 else axis for axis in axes)
        return torch.squeeze(data, dim=axes)
    if op == "Transpose":
        data = inputs[0]
        perm = _list(attrs.get("perm", list(reversed(range(data.dim())))))
        return data.permute(perm).contiguous()
    if op == "Reshape":
        data = inputs[0]
        target = _list(inputs[1])
        allowzero = int(attrs.get("allowzero", 0))
        if allowzero not in (0, 1):
            raise RuntimeError(f"unsupported Reshape allowzero={allowzero}")
        resolved = []
        inferred = []
        for index, dim in enumerate(target):
            if dim == -1:
                inferred.append(index)
                resolved.append(-1)
            elif dim == 0 and allowzero == 0:
                if index >= data.dim():
                    raise RuntimeError("Reshape allowzero=0 index exceeds input rank")
                resolved.append(int(data.shape[index]))
            else:
                resolved.append(dim)
        if len(inferred) > 1:
            raise RuntimeError("Reshape may contain at most one -1")
        if inferred:
            known = 1
            for dim in resolved:
                if dim != -1:
                    known *= dim
            if known == 0 or data.numel() % known:
                raise RuntimeError("Reshape cannot infer an integral dimension")
            resolved[inferred[0]] = data.numel() // known
        if math.prod(resolved) != data.numel():
            raise RuntimeError(f"Reshape element count differs: {target} -> {resolved}")
        return data.reshape(resolved)
    if op == "Cast":
        data = inputs[0]
        target = int(attrs["to"])
        if target == ONNX_FLOAT:
            return data.to(device=float_device, dtype=torch.float32)
        if target == ONNX_INT64:
            return data.to(dtype=torch.int64, device="cpu")
        raise RuntimeError(f"unsupported Cast target: {target}")
    if op == "MatMul":
        return torch.matmul(inputs[0], inputs[1])
    if op == "Einsum":
        return torch.einsum(_bytes(attrs["equation"]), inputs[0], inputs[1])
    if op == "ConstantOfShape":
        shape = _list(inputs[0])
        tensor = attrs.get("value")
        if tensor is None:
            return torch.zeros(shape, dtype=torch.float32)
        array = numpy_helper.to_array(tensor)
        if array.size != 1:
            raise RuntimeError("ConstantOfShape value must contain one element")
        dtype = torch.float32 if array.dtype == np.float32 else torch.int64
        return torch.full(
            shape,
            float(array.reshape(-1)[0])
            if dtype == torch.float32
            else int(array.reshape(-1)[0]),
            dtype=dtype,
        )
    raise RuntimeError(f"unsupported operator: {op}")


class LamaOnnxGraph:
    def __init__(self, path, device):
        if sha256_file(path) != EXPECTED_SHA256:
            raise ValueError("LaMa checkpoint does not match the pinned ONNX graph")
        self.device = torch.device(device)
        graph = onnx.load(str(path), load_external_data=False).graph
        self.inputs = [value.name for value in graph.input]
        self.output = graph.output[0].name
        self.nodes = [
            (
                node.op_type,
                tuple(name for name in node.input if name),
                node.output[0],
                _attrs(node),
            )
            for node in graph.node
        ]
        self.initializers = {
            tensor.name: numpy_to_torch(numpy_helper.to_array(tensor), self.device)
            for tensor in graph.initializer
        }
        self.uses = Counter(name for _, inputs, _, _ in self.nodes for name in inputs)

    def __call__(self, image, mask):
        values = dict(
            zip(self.inputs, (image.to(self.device), mask.to(self.device)), strict=True)
        )
        uses = self.uses.copy()
        for op, inputs, name, attrs in self.nodes:
            if op == "Constant":
                array = numpy_helper.to_array(attrs["value"])
                # Integer shape and indexing tensors stay on the host.
                device = self.device if array.dtype == np.float32 else "cpu"
                output = numpy_to_torch(array, device)
            else:
                operands = [
                    self.initializers[key] if key in self.initializers else values[key]
                    for key in inputs
                ]
                output = execute_operator(op, operands, attrs, self.device)
            if output.is_floating_point() and output.device != self.device:
                raise RuntimeError(
                    f"LaMa operator {op} returned {name} on {output.device}"
                )
            if uses[name] or name == self.output:
                values[name] = output
            for key in inputs:
                uses[key] -= 1
                if uses[key] == 0 and key != self.output:
                    values.pop(key, None)
        return values[self.output]
