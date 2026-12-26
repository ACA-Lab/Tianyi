"""Run the BF16 SD 3.5 export one graph at a time on MetaX C500."""

import math
import mmap
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500.sdxl_turbo_tensorrt.graph import DTYPES, Graph, compute

OPS = {
    "Abs": torch.abs,
    "Greater": torch.gt,
    "Less": torch.lt,
    "Log": torch.log,
    "Min": torch.minimum,
    "Pow": torch.pow,
    "Sqrt": torch.sqrt,
    "Sub": torch.sub,
    "Tanh": torch.tanh,
}


def initializer(tensor, folder, buffers):
    dtype = DTYPES[tensor.data_type]
    shape = tuple(tensor.dims)
    if tensor.external_data:
        meta = {item.key: item.value for item in tensor.external_data}
        path = folder / meta["location"]
        if path not in buffers:
            with path.open("rb") as f:
                buffers[path] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        data = torch.frombuffer(
            buffers[path],
            dtype=dtype,
            count=math.prod(shape),
            offset=int(meta.get("offset", 0)),
        )
    elif tensor.raw_data:
        data = torch.frombuffer(bytearray(tensor.raw_data), dtype=dtype)
    else:
        values = tensor.int64_data if dtype == torch.int64 else tensor.float_data
        data = torch.tensor(values, dtype=dtype)
    return data.reshape(shape)


class BF16Graph(Graph):
    def load_weights(self, graph, folder):
        buffers = {}
        return {t.name: initializer(t, folder, buffers) for t in graph.initializer}

    @contextmanager
    def on_device(self):
        # Keep shape expressions on CPU while the active weights are on C500.
        host = self.weights
        self.weights = {
            name: t.to("cuda") if t.is_floating_point() and t.ndim else t
            for name, t in host.items()
        }
        try:
            yield self
        finally:
            self.weights = host
            torch.cuda.empty_cache()

    @staticmethod
    def compute(op, attrs, x, *args):
        if op in {"Add", "Mul", "Div", "Sub", "MatMul", "Where", "Concat"}:
            inputs = (x, *args)
            if any(t.is_cuda for t in inputs):
                x, *args = [
                    t.to("cuda") if t.ndim and not t.is_cuda else t for t in inputs
                ]
        if op in OPS:
            return OPS[op](x, *args)
        if op == "Shape":
            return torch.tensor(
                x.shape[attrs.get("start", 0) : attrs.get("end")], dtype=torch.long
            )
        if op == "Range":
            return torch.arange(x.item(), args[0].item(), args[1].item(), dtype=x.dtype)
        if op == "Gather":
            axis = attrs.get("axis", 0) % x.ndim
            return x[(slice(None),) * axis + (args[0].to(x.device).long(),)]
        if op == "Slice":
            start, end, *rest = args
            axes = rest[0].tolist() if rest else range(start.numel())
            steps = rest[1].tolist() if len(rest) > 1 else [1] * start.numel()
            index = [slice(None)] * x.ndim
            for i, first, last, step in zip(
                axes, start.tolist(), end.tolist(), steps, strict=True
            ):
                index[i] = slice(first, last, step)
            return x[tuple(index)]
        if op == "Gemm":
            weight, bias = args
            return torch.addmm(
                bias,
                x.T if attrs.get("transA") else x,
                weight.T if attrs.get("transB") else weight,
            )
        if op == "ReduceMean":
            return x.mean(
                dim=tuple(args[0].tolist()), keepdim=bool(attrs.get("keepdims", 1))
            )
        if op == "Einsum":
            return torch.einsum(attrs["equation"].decode(), x, *args)
        if op == "LayerNormalization":
            return F.layer_norm(
                x,
                x.shape[attrs.get("axis", -1) :],
                *args,
                eps=attrs.get("epsilon", 1e-5),
            )
        if op == "ConstantOfShape":
            value = initializer(attrs["value"], None, {})
            return torch.full(x.tolist(), value.item(), dtype=value.dtype)
        return compute(op, attrs, x, *args)
