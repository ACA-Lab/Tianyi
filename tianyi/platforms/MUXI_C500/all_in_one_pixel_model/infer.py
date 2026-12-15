"""Generate pixel art with All-In-One Pixel Model on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models import stable_diffusion
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.pattern_diffusion.infer import (
    clip_layer_norm,
    widen_residual,
)

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/all_in_one_pixel_model/config.json"
)


def clip_projection(layer, hidden):
    # Round the product to FP16 before adding the CLIP projection bias.
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        return F.linear(hidden.float(), layer.weight.float()).half() + layer.bias
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def unet_group_norm(layer, hidden):
    groups = layer.num_groups
    batch, channels = hidden.shape[:2]
    x = hidden.float().reshape(batch, groups, channels // groups, -1)
    # The kernel stores group statistics in FP16 before the FP32 affine step.
    mean = x.mean((2, 3), keepdim=True).half().float()
    variance = x.var((2, 3), correction=0, keepdim=True)
    inv_std = (variance + layer.eps).rsqrt().half().float()
    scale = inv_std * layer.weight.float().view(1, groups, -1, 1)
    bias = layer.bias.float().view(1, groups, -1, 1) - scale * mean
    return torch.addcmul(bias, x, scale).half().view_as(hidden).contiguous()


def load_pipeline(config):
    pipe = stable_diffusion.load_pipeline(config)
    text_model = pipe.text_encoder.text_model
    text_model.encoder.layers[0].register_forward_pre_hook(widen_residual)
    for layer in text_model.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)
    for block in text_model.encoder.layers:
        attn = block.self_attn
        for layer in (attn.q_proj, attn.k_proj, attn.v_proj):
            layer.forward = partial(clip_projection, layer)
    for layer in pipe.unet.modules():
        if type(layer) is torch.nn.GroupNorm:
            layer.forward = partial(unet_group_norm, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
