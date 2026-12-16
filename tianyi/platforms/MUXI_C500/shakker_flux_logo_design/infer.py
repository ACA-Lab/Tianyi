"""Generate logos with the Shakker FLUX.1-dev LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models import flux_lora_fp16
from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/shakker_flux_logo_design/config.json"
)


def t5_projection(layer, x):
    # The FP16 running sum is rounded after each 1,024-channel product.
    total = 0
    with torch.autocast("cuda", enabled=False):
        for start in range(0, x.shape[-1], 1024):
            part = slice(start, start + 1024)
            product = F.linear(x[..., part].float(), layer.weight[:, part].float())
            total = (total + product).half().float()
    return total.half()


def decoder_norm(layer, x):
    # The final decoder variance can exceed the FP16 range.
    with torch.autocast("cuda", enabled=False):
        groups = x.float().reshape(x.shape[0], layer.num_groups, -1)
        variance, mean = torch.var_mean(groups, dim=2, correction=0, keepdim=True)
        normalized = (groups - mean) * torch.rsqrt(variance + layer.eps)
        scale = layer.weight.float()[None, :, None, None]
        bias = layer.bias.float()[None, :, None, None]
        return (normalized.reshape_as(x) * scale + bias).to(x.dtype)


def load_pipeline(config):
    pipe = flux_lora_fp16.load_pipeline(config)
    for block in pipe.text_encoder_2.encoder.block:
        mlp = block.layer[1].DenseReluDense
        for layer in (mlp.wi_0, mlp.wi_1):
            layer.forward = partial(t5_projection, layer)
    norm = pipe.vae.decoder.conv_norm_out
    norm.forward = partial(decoder_norm, norm)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
