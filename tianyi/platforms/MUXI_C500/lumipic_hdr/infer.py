"""Produce a scene-linear OpenEXR image and a tonemapped PNG on MetaX C500."""

from pathlib import Path
from types import MethodType
from unittest.mock import patch

import peft.tuners.lora.model as lora
import torch
from diffusers.pipelines.flux2 import pipeline_flux2_klein
from torch.nn import functional as F

from tianyi.models.lumipic_hdr import infer
from tianyi.platforms.MUXI_C500._linear import token_projection
from tianyi.platforms.MUXI_C500.diffusion_noise import initial_noise


def tiled_linear(layer, x):
    weight = layer.weight
    if x.dtype != weight.dtype or x.ndim == 1:
        return F.linear(x, weight)
    values = x.reshape(-1, weight.size(1))
    count = len(values)
    if count <= 256:
        output = F.linear(F.pad(values, (0, 0, 0, 256 - count)), weight)
    else:
        if count % 128:
            values = F.pad(values, (0, 0, 0, -count % 128))
        output = token_projection(values, weight, columns=1024)
    return output[:count].reshape(*x.shape[:-1], weight.size(0))


def group_norm(layer, x):
    groups = x.reshape(len(x), layer.num_groups, -1)
    values = F.layer_norm(groups, (groups.size(-1),), eps=layer.eps).reshape_as(x)
    shape = (1, x.size(1)) + (1,) * (x.ndim - 2)
    return torch.addcmul(layer.bias.view(shape), values, layer.weight.view(shape))


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    pipe = infer.load_pipeline(config)
    for layer in pipe.vae.decoder.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = MethodType(group_norm, layer)
    # Leave adapter wrappers and the language model head in place.
    for module in (pipe.transformer, pipe.text_encoder):
        for name, layer in module.named_modules():
            if (
                type(layer) is torch.nn.Linear
                and name != "lm_head"
                and layer.bias is None
                and layer.weight.dtype in (torch.bfloat16, torch.float16)
            ):
                layer.forward = MethodType(tiled_linear, layer)
    return pipe


if __name__ == "__main__":
    with patch.object(pipeline_flux2_klein, "randn_tensor", initial_noise):
        infer.run_cli(
            load_pipeline,
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
