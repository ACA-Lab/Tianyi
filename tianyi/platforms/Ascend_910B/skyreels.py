"""Keep SkyReels weights in BF16 while running the time projections and norms in FP32."""

from types import MethodType

import torch
import torch.nn.functional as F


def _float(tensor):
    return tensor.float() if tensor is not None else None


def _forward_fp32(layer, x):
    with torch.autocast(x.device.type, enabled=False):
        weight, bias = _float(layer.weight), _float(layer.bias)
        if isinstance(layer, torch.nn.Linear):
            return F.linear(x.float(), weight, bias)
        return F.layer_norm(x.float(), layer.normalized_shape, weight, bias, layer.eps)


def use_fp32_projections(model):
    projections = ("time_embedding.", "time_projection.", "fps_projection.")
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.LayerNorm) or (
            isinstance(layer, torch.nn.Linear)
            and (name.startswith(projections) or name == "head.head")
        ):
            layer.forward = MethodType(_forward_fp32, layer)
