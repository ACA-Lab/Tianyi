"""Generate an image with the CutAway embedding on MLU590."""

from functools import partial
from struct import pack, unpack

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run


def group_norm(layer, forward, eps, value):
    if value.ndim != 4 or value.dtype != torch.float16:
        return forward(value)

    x = value.contiguous()
    batch, channels = x.shape[:2]
    groups = layer.num_groups
    # Keep the group statistics and both affine operations in FP16.
    rows = x.reshape(batch, groups, -1)
    variance, mean = torch.var_mean(rows, dim=-1, correction=0, keepdim=True)
    scale = torch.rsqrt(variance + eps) * layer.weight.reshape(1, groups, -1)
    offset = torch.addcmul(layer.bias.reshape(1, groups, -1), -scale, mean)
    shape = (batch, channels, 1, 1)
    return torch.addcmul(offset.reshape(shape), x, scale.reshape(shape))


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.sd21_textual_inversion import load_pipeline as load_sd21

    torch.set_num_threads(4)
    pipe = load_sd21(config, device="cpu").to("mlu:0")
    for model in (pipe.unet, pipe.vae):
        for layer in model.modules():
            if isinstance(layer, torch.nn.GroupNorm):
                eps = unpack("e", pack("e", layer.eps))[0]
                layer.forward = partial(group_norm, layer, layer.forward, eps)
    return pipe


if __name__ == "__main__":
    run(
        "cutaway",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
