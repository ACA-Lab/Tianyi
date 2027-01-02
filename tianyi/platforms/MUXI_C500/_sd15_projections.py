"""Fixed-size UNet projections for Stable Diffusion 1.x on MetaX C500."""

from functools import partial

import torch
from torch.nn import functional as F


def project(layer, x, *, rows, columns):
    values = x.reshape(-1, layer.in_features)
    count = len(values)
    if count > rows:
        return F.linear(x, layer.weight, layer.bias)

    # Pad only independent rows and outputs so each FP16 dot product stays intact.
    if count < rows:
        values = F.pad(values, (0, 0, 0, rows - count))
    weight, bias = layer.weight, layer.bias
    padding = -layer.out_features % columns
    if padding:
        weight = F.pad(weight, (0, 0, 0, padding))
        bias = F.pad(bias, (0, padding))
    blocks = [
        F.linear(values, w, b)
        for w, b in zip(weight.split(columns), bias.split(columns))
    ]
    output = torch.cat(blocks, dim=1)[:count, : layer.out_features].contiguous()
    return output.view(*x.shape[:-1], layer.out_features)


def use_fixed_projections(unet):
    for name, layer in unet.named_modules():
        if not isinstance(layer, torch.nn.Linear) or layer.bias is None:
            continue
        shape = (layer.in_features, layer.out_features)
        if name == "time_embedding.linear_2" or name.endswith(".time_emb_proj"):
            layer.forward = partial(project, layer, rows=8, columns=128)
        elif name.endswith(".to_out.0") and shape == (640, 640):
            layer.forward = partial(project, layer, rows=2048, columns=656)
        elif name.endswith(".ff.net.2") and shape == (5120, 1280):
            layer.forward = partial(project, layer, rows=192, columns=640)
