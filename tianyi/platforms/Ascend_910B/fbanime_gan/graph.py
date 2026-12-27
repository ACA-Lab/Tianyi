"""FP32 interpreter for the two frozen FBAnimeGAN graphs only."""

from collections import Counter

import onnx
import torch
import torch.nn.functional as F


class Graph:
    def __init__(self, filename, device):
        graph = onnx.load(filename).graph
        self.params = {}
        for value in graph.initializer:
            x = torch.from_numpy(onnx.numpy_helper.to_array(value).copy())
            self.params[value.name] = x.to(device) if x.is_floating_point() else x
        self.output = graph.output[0].name
        self.nodes = [
            (
                n.op_type,
                list(n.input),
                list(n.output),
                {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute},
            )
            for n in graph.node
        ]
        self.refs = Counter(k for n in graph.node for k in n.input)
        self.checked = set()

    def __call__(self, **inputs):
        vals = {**self.params, **inputs}
        refs = self.refs.copy()
        for op, names, outputs, a in self.nodes:
            args = [vals[k] for k in names]
            y = self.run(op, a, names, *args)
            if op == "Split":
                vals.update(zip(outputs, y, strict=True))
            else:
                vals[outputs[0]] = y
            for k in names:
                refs[k] -= 1
                if not refs[k]:
                    del vals[k]
        return vals[self.output]

    def run(self, op, a, names, x, b=None, c=None, d=None, e=None, *more):
        if op == "Mul":
            return x * b
        if op == "Add":
            return x + b
        if op == "Sub":
            return x - b
        if op == "Div":
            return x / b
        if op == "Sqrt":
            return x.sqrt()
        if op == "Shape":
            return torch.tensor(list(x.shape), dtype=torch.long)
        if op == "Gather":
            if a["axis"] != 0:
                raise ValueError("Expected a gather along axis 0")
            return x[b.tolist()]
        if op == "Slice":
            slices = [slice(None)] * x.ndim
            for axis, start, end, step in zip(
                d.tolist(),
                b.tolist(),
                c.tolist(),
                e.tolist() if e is not None else [1] * len(b),
            ):
                slices[axis] = slice(start, end, step)
            return x[tuple(slices)]
        if op == "Tile":
            return x.repeat(b.tolist())
        if op == "Expand":
            return x.expand(b.tolist())
        if op == "Reshape":
            return x.reshape(b.tolist())
        if op == "Unsqueeze":
            return x.unsqueeze(a["axes"][0])
        if op == "Squeeze":
            return x.squeeze(a["axes"][0])
        if op == "Transpose":
            return x.permute(a["perm"])
        if op == "Concat":
            return torch.cat(
                [t for t in (x, b, c, d, e, *more) if t is not None], dim=a["axis"]
            )
        if op == "Split":
            return torch.split(x, a["split"], dim=a["axis"])
        if op == "ReduceMean":
            return x.mean(dim=a["axes"], keepdim=bool(a["keepdims"]))
        if op == "ReduceSum":
            return x.sum(dim=a["axes"], keepdim=bool(a["keepdims"]))
        if op == "LeakyRelu":
            return F.leaky_relu(x, a["alpha"])
        if op == "Gemm":
            return (x @ (b.t() if a["transB"] else b)) + c
        if op == "Pad":
            if a.get("mode", b"constant") != b"constant":
                raise ValueError("Expected constant padding")
            if c is not None and names[2] not in self.checked:
                if c.item() != 0:
                    raise ValueError("Expected zero padding")
                self.checked.add(names[2])
            pads = b.tolist()
            for i, (left, right) in enumerate(zip(pads[: x.ndim], pads[x.ndim :])):
                if not (left or right):
                    continue
                if left < 0 or right < 0:
                    raise ValueError("Negative padding")
                shape = list(x.shape)
                parts = [x]
                if left:
                    shape[i] = left
                    parts.insert(0, x.new_zeros(shape))
                if right:
                    shape[i] = right
                    parts.append(x.new_zeros(shape))
                x = torch.cat(parts, dim=i)
            return x
        if op == "ConvTranspose":
            return F.conv_transpose2d(x, b, stride=a["strides"], padding=a["pads"][:2])
        if op == "Conv":
            kwargs = dict(stride=a["strides"], padding=a["pads"][:2])
            if a["group"] == 1:
                return F.conv2d(x, b, **kwargs)
            # Repeated FIR kernel, channels are independent.
            if b.shape[:2] != (x.shape[1], 1) or a["group"] != x.shape[1]:
                raise ValueError("Expected a depthwise filter")
            if names[1] not in self.checked:
                wt = b.cpu()
                if not torch.equal(wt, wt[:1].expand_as(wt)):
                    raise ValueError("Expected one shared filter across all channels")
                self.checked.add(names[1])
            y = F.conv2d(x.flatten(0, 1).unsqueeze(1), b[:1], **kwargs)
            return y.reshape(*x.shape[:2], *y.shape[2:])
        raise NotImplementedError(op)
