"""Generate images with AltDiffusion-m9 on MLU590."""

from functools import partial
from pathlib import Path
from struct import pack, unpack

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_layer_norm
from tianyi.platforms.MLU_590.sd15_diffusers import apply_fp16_bias, prepare_runtime


def group_norm(layer, original, eps, value):
    if value.ndim != 4 or value.dtype != torch.float16:
        return original(value)

    x = value.contiguous()
    n, c, h, w = x.shape
    groups = layer.num_groups
    _, mean, inv_std = torch.native_group_norm(
        x, layer.weight, layer.bias, n, c, h * w, groups, eps
    )
    # Keep both affine operations in FP16 using the statistics returned by CNNL.
    scale = layer.weight.view(1, groups, -1) * inv_std.view(n, groups, 1)
    offset = torch.addcmul(
        layer.bias.view(1, groups, -1), -scale, mean.view(n, groups, 1)
    )
    return torch.addcmul(offset.view(n, c, 1, 1), x, scale.view(n, c, 1, 1))


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.alt_diffusion_m9 import infer

    pipe = infer.load_pipeline(config, device="mlu:0")
    use_fp16_layer_norm(pipe.unet, pipe.text_encoder)
    for model in (pipe.unet, pipe.vae):
        for layer in model.modules():
            if isinstance(layer, torch.nn.GroupNorm):
                eps = unpack("e", pack("e", layer.eps))[0]
                layer.forward = partial(group_norm, layer, layer.forward, eps)
    return apply_fp16_bias(pipe)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/alt_diffusion_m9/config.json"
    run_cli(load_pipeline, config, __doc__)
