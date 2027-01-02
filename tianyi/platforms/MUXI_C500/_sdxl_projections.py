"""Fixed projection sizes for SDXL on MetaX C500."""

from functools import partial

import torch
from torch.nn import functional as F

from ._sd15_projections import project


def short_projection(layer, x):
    # CLIP-G processes a single prompt and the UNet pairs both guidance branches.
    count = x.numel() // layer.in_features
    if x.dtype == torch.float16 and x.is_contiguous():
        if (
            count == 2
            and layer.in_features == 1280
            and layer.out_features in (320, 640, 1280)
        ):
            return project(layer, x, rows=8, columns=128)
        if count == 77 and (layer.in_features, layer.out_features) == (5120, 1280):
            return project(layer, x, rows=77, columns=800)
        if count == 2048 and layer.in_features == layer.out_features == 640:
            return project(layer, x, rows=2048, columns=672)
    return F.linear(x, layer.weight, layer.bias)


def use_short_projections(pipe, *, clip_layer=".mlp.fc2"):
    for component in (pipe.text_encoder_2, pipe.unet):
        for name, layer in component.named_modules():
            if type(layer) is not torch.nn.Linear or layer.bias is None:
                continue
            if (
                name in ("time_embedding.linear_2", "add_embedding.linear_2")
                or name.endswith((".time_emb_proj", clip_layer))
                or layer.in_features == layer.out_features == 640
            ):
                layer.forward = partial(short_projection, layer)
