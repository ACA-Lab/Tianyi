"""Run Dungeons-and-Diffusion on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from torch.nn import Conv2d
from torch.nn.functional import conv2d

from tianyi.models.dungeons_and_diffusion import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import fp16_normal

LATENT_SHAPE = (1, 4, 64, 64)


def convolve(layer, weight, bias, value):
    with torch.backends.cudnn.flags(
        enabled=True, benchmark=False, deterministic=False, allow_tf32=False
    ):
        result = conv2d(
            value.float(),
            weight,
            bias,
            layer.stride,
            layer.padding,
            layer.dilation,
            layer.groups,
        )
    return result.to(value.dtype)


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    for layer in pipe.unet.modules():
        if isinstance(layer, Conv2d):
            weight = layer.weight.detach().float()
            bias = None if layer.bias is None else layer.bias.detach().float()
            layer.forward = partial(convolve, layer, weight, bias)
    return pipe


def draw_noise(shape, generator=None, device=None, dtype=None, layout=None):
    if tuple(shape) != LATENT_SHAPE or dtype != torch.float16:
        raise RuntimeError("Dungeons-and-Diffusion expects one 512 × 512 FP16 sample.")
    offset = generator.get_offset()
    noise = fp16_normal(generator.initial_seed(), offset, LATENT_SHAPE)
    generator.set_offset(offset + 4)
    return torch.from_numpy(noise).to(device=device)


def generate(pipe, prompt, **sampling):
    original_draw = pipeline_stable_diffusion.randn_tensor
    pipeline_stable_diffusion.randn_tensor = draw_noise
    try:
        return infer.generate_image(pipe, prompt, **sampling)
    finally:
        pipeline_stable_diffusion.randn_tensor = original_draw


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
