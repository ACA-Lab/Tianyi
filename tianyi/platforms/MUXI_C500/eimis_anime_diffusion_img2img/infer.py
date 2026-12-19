"""Edit 768 × 512 images with EimisAnimeDiffusion 1.0v on C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion_img2img
from diffusers.utils.torch_utils import randn_tensor
from torch.nn import functional as F

from tianyi.models.eimis_anime_diffusion_img2img import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw(offset, shape, *, generator, device, dtype):
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel(), start_offset=offset)
    return noise.copy_(torch.from_numpy(values.astype("float16")).view_as(noise))


def convolve(layer, x):
    # The A100 decoder rounds the convolution to FP16 before adding the bias.
    y = F.conv2d(
        x, layer.weight, None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return y + layer.bias.view(1, -1, 1, 1)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for name, layer in pipe.vae.decoder.named_modules():
        if name != "conv_in" and isinstance(layer, torch.nn.Conv2d):
            layer.forward = partial(convolve, layer)
    return pipe


if __name__ == "__main__":
    # The VAE samples the posterior first. PNDM noise starts four counters later.
    with (
        patch.object(vae, "randn_tensor", partial(draw, 0)),
        patch.object(
            pipeline_stable_diffusion_img2img, "randn_tensor", partial(draw, 4)
        ),
    ):
        infer.run_cli(
            load_pipeline,
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
