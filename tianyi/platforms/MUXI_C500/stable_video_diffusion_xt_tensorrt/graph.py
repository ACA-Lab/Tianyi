"""Execute SVD-XT's optimized temporal UNet graph on MetaX C500."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_func
from onnx import numpy_helper

from tianyi.platforms.MUXI_C500.sdxl_turbo_tensorrt.graph import Graph, compute


class SpatialAttention(NamedTuple):
    query: torch.Tensor
    key: torch.Tensor

    def apply(self, value):
        # The graph scales Q and K before MatMul. Scaling again changes the attention.
        output = flash_attn_func(
            self.query.transpose(1, 2).contiguous(),
            self.key.transpose(-2, -1).transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            dropout_p=0.0,
            softmax_scale=1.0,
            causal=False,
        )
        return output.transpose(1, 2)


class TemporalUNet(Graph):
    def load_weights(self, graph, folder):
        scales = {n.input[2] for n in graph.node if n.op_type == "Resize"}
        weights = {}
        for t in graph.initializer:
            array = numpy_helper.to_array(t, base_dir=str(folder))
            value = torch.from_numpy(array.copy())
            if value.is_floating_point() and t.name not in scales:
                value = value.to("cuda")
            weights[t.name] = value
        return weights

    @staticmethod
    def compute(op, attrs, x, *args):
        # Fuse MatMul, Softmax and MatMul for the 48 x 80 attention maps.
        if isinstance(x, SpatialAttention):
            if op == "Softmax":
                return x
            return x.apply(args[0])
        if op == "MatMul" and x.shape == (50, 5, 3840, 64) and args[0].size(-1) == 3840:
            return SpatialAttention(x, args[0])
        if op == "Shape":
            return torch.tensor(x.shape, dtype=torch.long)
        if op == "Cast":
            result = compute(op, attrs, x)
            return result.to("cuda") if result.is_floating_point() else result
        if op == "ConstantOfShape":
            value = torch.from_numpy(numpy_helper.to_array(attrs["value"]).copy())
            return torch.full(
                x.tolist(), value.item(), dtype=value.dtype, device="cuda"
            )
        if op == "Gather":
            axis = attrs["axis"]
            if args[0].ndim == 0:
                return x.select(axis, args[0].item())
            return x.index_select(axis, args[0].to(x.device))
        if op == "Tile":
            return x.repeat(args[0].tolist())
        if op == "Expand":
            return x.expand(torch.broadcast_shapes(x.shape, tuple(args[0].tolist())))
        if op == "Sub":
            return x - args[0]
        if op == "Conv":
            conv = F.conv3d if x.ndim == 5 else F.conv2d
            return conv(
                x,
                *args,
                stride=attrs["strides"],
                padding=attrs["pads"][: x.ndim - 2],
                dilation=attrs["dilations"],
                groups=attrs["group"],
            )
        if op == "Gemm":
            return F.linear(x, *args)
        if op == "InstanceNormalization":
            return F.group_norm(x, x.shape[1], *args, eps=attrs["epsilon"])
        if op == "LayerNormalization":
            return F.layer_norm(x, (x.size(-1),), *args, eps=attrs["epsilon"])
        return compute(op, attrs, x, *args)
