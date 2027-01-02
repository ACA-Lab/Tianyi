"""Fixed-size UNet projections for Stable Diffusion 1.x on MetaX C500."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.models import stable_diffusion


def project(layer, x, *, rows, columns, tile_rows=False):
    if tile_rows and (x.dtype != torch.float16 or not x.is_contiguous()):
        return F.linear(x, layer.weight, layer.bias)
    values = x.reshape(-1, layer.in_features)
    count = len(values)
    if count > rows and not tile_rows:
        return F.linear(x, layer.weight, layer.bias)

    # Pad only independent rows and outputs so each FP16 dot product stays intact.
    if count < rows:
        values = F.pad(values, (0, 0, 0, rows - count))
    weight, bias = layer.weight, layer.bias
    padding = -layer.out_features % columns
    if padding:
        weight = F.pad(weight, (0, 0, 0, padding))
        bias = F.pad(bias, (0, padding))

    def linear(block):
        parts = [
            F.linear(block, w, b)
            for w, b in zip(weight.split(columns), bias.split(columns))
        ]
        return torch.cat(parts, dim=1)

    if tile_rows:
        output = torch.cat([linear(block) for block in values.split(rows)])
    else:
        output = linear(values)
    output = output[:count, : layer.out_features].contiguous()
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


def load_tiled_pipeline(config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = stable_diffusion.load_pipeline(config)
    for name, layer in pipe.unet.named_modules():
        if type(layer) is not torch.nn.Linear or layer.bias is None:
            continue
        width, channels = layer.in_features, layer.out_features
        if width == 1280 and (
            name == "time_embedding.linear_2" or name.endswith(".time_emb_proj")
        ):
            rows, columns = 8, 128
        elif width == channels == 640 and name.endswith(".to_out.0"):
            rows, columns = 2048, 672
        elif (width, channels) == (5120, 1280):
            rows, columns = 192, 640
        else:
            continue
        layer.forward = partial(
            project, layer, rows=rows, columns=columns, tile_rows=True
        )
    return pipe
