"""Execute the published SDXL Turbo ONNX nodes with C500 PyTorch kernels."""

import math

import onnx
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

DTYPES = {
    TensorProto.BFLOAT16: torch.bfloat16,
    TensorProto.FLOAT: torch.float32,
    TensorProto.FLOAT16: torch.float16,
    TensorProto.INT64: torch.int64,
    TensorProto.INT32: torch.int32,
    TensorProto.BOOL: torch.bool,
}

OPS = {
    "Add": torch.add,
    "Cos": torch.cos,
    "Equal": torch.eq,
    "Erf": torch.erf,
    "MatMul": torch.matmul,
    "Mul": torch.mul,
    "Sigmoid": torch.sigmoid,
    "Sin": torch.sin,
    "Where": torch.where,
}


def gather(x, indices, axis):
    axis %= x.ndim
    indices = indices.long().remainder(x.shape[axis])
    result = x.index_select(axis, indices.flatten())
    return result.reshape((*x.shape[:axis], *indices.shape, *x.shape[axis + 1 :]))


def slice_tensor(x, starts, ends, axes=None, steps=None):
    axes = range(starts.numel()) if axes is None else axes.tolist()
    steps = [1] * starts.numel() if steps is None else steps.tolist()
    for axis, start, end, step in zip(
        axes, starts.tolist(), ends.tolist(), steps, strict=True
    ):
        bounds = slice(start, end, step).indices(x.shape[axis])
        x = x.index_select(axis, torch.arange(*bounds, device=x.device))
    return x


def compute(op, attrs, x, *args):
    if op in OPS:
        return OPS[op](x, *args)
    if op == "Cast":
        return x.to(DTYPES[attrs["to"]])
    if op == "Shape":
        return torch.tensor(x.shape, dtype=torch.long, device=x.device)
    if op == "Reshape":
        shape = args[0].tolist()
        if not attrs.get("allowzero"):
            shape = [size or x.shape[i] for i, size in enumerate(shape)]
        return x.reshape(shape)
    if op == "Flatten":
        axis = attrs.get("axis", 1)
        return x.reshape(math.prod(x.shape[:axis]), math.prod(x.shape[axis:]))
    if op == "Gather":
        return gather(x, args[0], attrs.get("axis", 0))
    if op == "Unsqueeze":
        rank = x.ndim + args[0].numel()
        for axis in sorted(i % rank for i in args[0].tolist()):
            x = x.unsqueeze(axis)
        return x
    if op == "Concat":
        return torch.cat((x, *args), dim=attrs["axis"])
    if op == "Slice":
        return slice_tensor(x, *args)
    if op == "Transpose":
        return x.permute(attrs["perm"])
    if op == "Expand":
        return torch.broadcast_to(x, args[0].tolist())
    if op == "ConstantOfShape":
        value = torch.from_numpy(numpy_helper.to_array(attrs["value"]).copy())
        return torch.full(x.tolist(), value.item(), device=x.device, dtype=value.dtype)
    if op == "Range":
        return torch.arange(
            x.item(), args[0].item(), args[1].item(), dtype=x.dtype, device=x.device
        )
    if op == "ArgMax":
        return x.argmax(
            dim=attrs.get("axis", 0), keepdim=bool(attrs.get("keepdims", 1))
        )
    if op == "Div":
        return torch.div(
            x, args[0], rounding_mode=None if x.is_floating_point() else "trunc"
        )
    if op == "Gemm":
        weight = args[0]
        if attrs.get("transA"):
            x = x.T
        if attrs.get("transB"):
            weight = weight.T
        product = attrs.get("alpha", 1.0) * (x @ weight)
        if len(args) > 1 and args[1] is not None:
            product = product + attrs.get("beta", 1.0) * args[1]
        return product
    if op == "Conv":
        return F.conv2d(
            x,
            *args,
            stride=attrs.get("strides", 1),
            padding=attrs.get("pads", [0, 0])[:2],
            dilation=attrs.get("dilations", 1),
            groups=attrs.get("group", 1),
        )
    if op == "InstanceNormalization":
        return F.instance_norm(
            x, weight=args[0], bias=args[1], eps=attrs.get("epsilon", 1e-5)
        )
    if op == "LayerNormalization":
        return F.layer_norm(x, args[0].shape, *args, eps=attrs.get("epsilon", 1e-5))
    if op == "Softmax":
        return x.softmax(dim=attrs.get("axis", -1))
    if op == "Resize":
        return F.interpolate(x, scale_factor=args[1].tolist()[2:], mode="nearest")
    raise ValueError(f"Unsupported ONNX operator {op}")


class Graph:
    compute = staticmethod(compute)

    def __init__(self, path, extra_outputs=()):
        graph = onnx.load(path, load_external_data=False).graph
        self.outputs = {out.name for out in graph.output} | set(extra_outputs)
        self.inputs = {
            v.name: DTYPES[v.type.tensor_type.elem_type] for v in graph.input
        }
        self.nodes = []
        # Release intermediates after their last consumer, retaining both CLIP outputs.
        last = {
            key: i for i, node in enumerate(graph.node) for key in node.input if key
        }
        for i, node in enumerate(graph.node):
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            (output,) = node.output
            drop = {key for key in node.input if key and last[key] == i} - self.outputs
            self.nodes.append((node.op_type, attrs, tuple(node.input), output, drop))
        self.weights = self.load_weights(graph, path.parent)

    def load_weights(self, graph, folder):
        return {
            t.name: torch.from_numpy(
                numpy_helper.to_array(t, base_dir=str(folder)).copy()
            ).to("cuda")
            for t in graph.initializer
        }

    def __call__(self, **inputs):
        values = self.weights.copy()
        values[""] = None
        for name, dtype in self.inputs.items():
            values[name] = inputs[name].to(dtype)
        for op, attrs, names, output, drop in self.nodes:
            values[output] = self.compute(op, attrs, *(values[name] for name in names))
            for name in drop:
                del values[name]
        return {name: values[name] for name in self.outputs}
