"""Edit a photo with TryOn7 Kontext on MetaX C500."""

from pathlib import Path

import torch
from diffusers.pipelines.flux import pipeline_flux_kontext
from torch.nn import functional as F

from tianyi.models.tryon7_kontext_lora import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

randn_tensor = pipeline_flux_kontext.randn_tensor
sdpa = F.scaled_dot_product_attention


def initial_noise(shape, *, generator, **kwargs):
    noise = randn_tensor(shape, generator=generator, **kwargs)
    values = normal(generator.initial_seed(), noise.numel())
    return noise.copy_(torch.from_numpy(values).view_as(noise).bfloat16())


def encode_rgb(x, weight, bias):
    # Accumulate RGB patches on the CPU. Round to BF16 before adding the bias.
    source = F.pad(x.cpu().float(), (1, 1, 1, 1))
    kernel = weight.cpu().float().flatten(1)
    bias = bias.cpu().view(1, -1, 1)
    rows = []
    for start in range(0, x.shape[-2], 128):
        patches = F.unfold(source[:, :, start : start + 130], 3)
        rows.append((kernel @ patches).bfloat16() + bias)
    return torch.cat(rows, dim=-1).view(1, weight.shape[0], *x.shape[-2:]).to(x.device)


def attention(query, key, value, *args, **kwargs):
    if query.size(-2) <= 4096:
        return sdpa(query, key, value, *args, **kwargs)
    return torch.cat(
        [
            sdpa(chunk, key, value, *args, **kwargs)
            for chunk in query.split(128, dim=-2)
        ],
        dim=-2,
    )


def load_pipeline(config):
    pipe, prefix = infer.load_pipeline(config)
    pipe.vae.encoder.conv_in._conv_forward = encode_rgb
    pipeline_flux_kontext.randn_tensor = initial_noise
    F.scaled_dot_product_attention = attention
    return pipe, prefix


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
