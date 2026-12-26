"""Execute Carve LaMa's fixed 512-square ONNX graph with torch_npu."""

from collections import Counter

import onnx
import torch
import torch.nn.functional as F


def tensor(t):
    return torch.from_numpy(onnx.numpy_helper.to_array(t).copy())


def op(k, a, v):
    if k == "Constant":
        return tensor(a["value"])
    x = v[0]
    if k == "Shape":
        return torch.tensor(tuple(x.shape), dtype=torch.int64)
    if k == "ConstantOfShape":
        return tensor(a["value"]).expand(x.tolist())
    if k == "Cast":
        return x.to({1: torch.float32, 7: torch.int64}[a["to"]])
    if k == "Gather":
        return x.select(a["axis"], int(v[1]))
    if k == "Range":
        return torch.arange(*[t.item() for t in v], dtype=x.dtype)
    if k == "Slice":
        ix = [slice(None)] * x.ndim
        for i, axis in enumerate(v[3].tolist()):
            ix[axis] = slice(
                int(v[1][i]), int(v[2][i]), int(v[4][i]) if len(v) > 4 else 1
            )
        for axis, section in enumerate(ix):
            if section.step and section.step < 0:
                start, end, step = section.indices(x.size(axis))
                x = x.flip((axis,))
                ix[axis] = slice(
                    x.size(axis) - 1 - start, x.size(axis) - 1 - end, -step
                )
        return x[tuple(ix)]
    if k == "Concat":
        return torch.cat(v, a["axis"])
    if k == "Transpose":
        return x.permute(a["perm"])
    if k == "Reshape":
        return x.reshape(v[1].tolist())
    if k in ("Squeeze", "Unsqueeze"):
        assert v[1].numel() == 1
        return getattr(x, k.lower())(int(v[1]))
    if k == "Pad":
        p = v[1].tolist()
        assert a["mode"] == b"reflect" and not any(p[:2] + p[4:6])
        return F.pad(x, (p[3], p[7], p[2], p[6]), "reflect") if any(p) else x
    if k == "Conv":
        assert not any(a["pads"]) and a["group"] == 1 and a["dilations"] == [1, 1]
        return F.conv2d(*v, stride=a["strides"])
    if k == "ConvTranspose":
        return F.conv_transpose2d(
            *v,
            stride=a["strides"],
            padding=a["pads"][:2],
            output_padding=a["output_padding"],
        )
    if k == "BatchNormalization":
        return F.batch_norm(x, v[3], v[4], v[1], v[2], eps=a["epsilon"])
    if k in ("MatMul", "Einsum"):
        assert k == "MatMul" or a["equation"] == b"ij,jk->ik"
        return x @ v[1]
    if k == "Mul":
        return x * v[1]
    if k == "Add":
        return x + v[1]
    if k == "Sub":
        return x - v[1]
    if k == "Div":
        return (
            x / v[1]
            if x.is_floating_point()
            else torch.div(x, v[1], rounding_mode="trunc")
        )
    if k == "Clip":
        return x.clamp(float(v[1]), float(v[2]))
    if k in ("Sin", "Cos", "Sqrt", "Relu", "Sigmoid", "Neg"):
        return getattr(torch, k.lower())(x)
    raise ValueError(k)


class LaMa:
    def __init__(self, path, device):
        g = onnx.load(path).graph
        self.static = {t.name: tensor(t) for t in g.initializer}
        self.device = device
        self.nodes = [
            (
                n.op_type,
                {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute},
                tuple(n.input),
                n.output[0],
            )
            for n in g.node
        ]
        assert len(self.nodes) == 17480
        self.first = True

    def __call__(self, image, mask):
        assert image.shape == (1, 3, 512, 512) and mask.shape == (1, 1, 512, 512)
        vals = dict(self.static, image=image, mask=mask)
        refs = Counter(key for _, _, args, _ in self.nodes for key in args)
        dynamic = {"image", "mask"}
        plan = []
        for node in self.nodes:
            k, a, args, out = node
            active = k != "Shape" and any(key in dynamic for key in args)
            if active:
                dynamic.add(out)
                plan.append(node)
                # Keep fixed shape controls on host. Transfer all neural network
                # and Fourier transform operands to the compute device once.
                if self.first and k in (
                    "Conv",
                    "ConvTranspose",
                    "BatchNormalization",
                    "MatMul",
                    "Einsum",
                    "Add",
                    "Sub",
                    "Mul",
                    "Div",
                ):
                    for name in args:
                        if name not in dynamic:
                            vals[name] = vals[name].to(self.device)
            vals[out] = op(k, a, [vals[key] for key in args])
            if active:
                assert vals[out].device == self.device
            for key in args:
                refs[key] -= 1
                if refs[key] == 0 and key in dynamic:
                    del vals[key]
        if self.first:
            self.nodes = plan
            self.static = {
                key: vals[key]
                for _, _, args, _ in plan
                for key in args
                if key not in dynamic
            }
            self.first = False
        return vals["output"]
