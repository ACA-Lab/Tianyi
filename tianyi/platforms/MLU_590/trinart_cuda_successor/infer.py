"""Generate a TrinArt Characters image on MLU590."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.dreammat.layers import convolution
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained

from . import clip


def input_conv(layer, x):
    # Both guidance branches see the same latent. Accumulate in CHW order.
    patches = F.unfold(x[:1].cpu().float(), 3, padding=1).transpose(1, 2).contiguous()
    weights = layer.weight.cpu().float().flatten(1)
    result = torch.zeros(1, patches.size(1), len(weights))
    for value, weight in zip(patches.unbind(2), weights.unbind(1), strict=True):
        result.addcmul_(value.unsqueeze(-1), weight)
    result = result.half() + layer.bias.cpu()
    return (
        result.transpose(1, 2)
        .reshape(1, -1, *x.shape[2:])
        .repeat(len(x), 1, 1, 1)
        .to(x.device)
    )


def group_norm(layer, x, *, on_cpu):
    device = "cpu" if on_cpu else x.device
    shape = (1, layer.num_groups, -1, 1)
    values = (
        x.to(device)
        .float()
        .reshape(len(x), layer.num_groups, x.size(1) // layer.num_groups, -1)
    )
    mean = values.mean((2, 3), keepdim=True).half().float()
    var = values.var((2, 3), correction=0, keepdim=True)
    scale = (var + layer.eps).rsqrt().half().float() * layer.weight.to(
        device
    ).float().view(shape)
    shift = layer.bias.to(device).float().view(shape) - scale * mean
    return torch.addcmul(shift, values, scale).half().view_as(x).to(x.device)


def load_pipeline(config):
    pipe = load_pretrained(config)
    clip.install(pipe.text_encoder)
    first_norm = pipe.unet.down_blocks[0].resnets[0].norm1
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            op = input_conv if layer is pipe.unet.conv_in else convolution
            layer.forward = partial(op, layer)
        elif isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer, on_cpu=layer is first_norm)
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    # PNDM makes no further draws.
    noise, _ = normal_noise(seed, 4 * 64 * 64)
    latents = torch.from_numpy(noise.astype("float16")).reshape(1, 4, 64, 64)
    generator = torch.Generator(device="mlu:0").manual_seed(seed)
    return pipe(
        prompt=prompt, latents=latents.to("mlu:0"), generator=generator, **sampling
    ).images[0]


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/trinart_cuda_successor/config.json"
    )
    torch.set_num_threads(8)
    run_cli(load_pipeline, config, __doc__, generate=generate)
