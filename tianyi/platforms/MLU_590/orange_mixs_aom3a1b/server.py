"""Run the OrangeMixs workflow with FP16 U-Net reductions on MLU590."""

import runpy
from functools import partial, wraps

import torch
import torch.nn.functional as F

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.timestep_embedding import timestep_frequencies


def convolution(layer, x):
    result = F.conv2d(
        x, layer.weight, None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    if layer.bias is not None:
        result = result + layer.bias.view(1, -1, 1, 1)
    return result


def group_norm(layer, x):
    batch, channels = x.shape[:2]
    groups = layer.num_groups
    value = x.float()
    grouped = value.reshape(batch, groups, -1)
    mean = grouped.mean(-1, keepdim=True)
    variance = ((grouped - mean) ** 2).mean(-1, keepdim=True)

    def per_channel(stat):
        rounded = stat.half().float().expand(-1, -1, channels // groups)
        return rounded.reshape(batch, channels, 1, 1)

    scale = per_channel(torch.rsqrt(variance + layer.eps)) * layer.weight.float().view(
        1, channels, 1, 1
    )
    bias = layer.bias.float().view(1, channels, 1, 1)
    offset = torch.addcmul(bias, per_channel(mean), scale, value=-1)
    return torch.addcmul(offset, value, scale).half()


def time_embedding(frequencies, timesteps, dim, max_period=10000, repeat_only=False):
    if dim != 320 or max_period != 10000 or repeat_only:
        raise ValueError(
            "OrangeMixs requires the 320-channel SD 1.5 timestep embedding"
        )
    angles = timesteps.cpu().float()[:, None] * frequencies
    return torch.cat([angles.cos(), angles.sin()], dim=-1).to(timesteps.device)


def time_projection(layer, x):
    # Round the three partial products before summing them in FP32.
    parts = zip(x.split(128, -1), layer.weight.split(128, -1), strict=True)
    total = sum(F.linear(a.float(), b.float()).half().float() for a, b in parts)
    return total.half() + layer.bias


def align_unet(unet):
    for layer in unet.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.forward = partial(convolution, layer)
        elif isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
    projection = unet.time_embed[0]
    projection.forward = partial(time_projection, projection)


def main():
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.sd
    from comfy.ldm.modules.diffusionmodules import openaimodel

    torch.set_num_threads(8)
    set_precision()
    openaimodel.timestep_embedding = partial(time_embedding, timestep_frequencies(320))
    load = comfy.sd.load_checkpoint_guess_config

    @wraps(load)
    def load_checkpoint(*args, **kwargs):
        result = load(*args, **kwargs)
        align_unet(result[0].model.diffusion_model)
        return result

    comfy.sd.load_checkpoint_guess_config = load_checkpoint
    runpy.run_path(str(COMFY / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
