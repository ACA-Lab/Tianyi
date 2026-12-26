"""Run FLUX Union Pro 2.0 FP8 with its published Canny map on MLU590."""

import math
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.controlnet import configure
from tianyi.platforms.MLU_590.flux_lora_rms_norm import rms_norm

sdpa = F.scaled_dot_product_attention


def attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if (
        query.shape != (1, 24, 2048, 128)
        or attn_mask is not None
        or dropout_p
        or is_causal
    ):
        return sdpa(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)

    # FLUX visits 64-key blocks in reverse order. Each block uses the running
    # maximum up to that point before rounding the probabilities to BF16.
    scores = query.float() @ key.flip(-2).float().transpose(-2, -1)
    tiles = scores.mul_(1 / math.sqrt(query.size(-1))).unflatten(-1, (-1, 64))
    peak = tiles.amax(-1)
    stride = 1
    while stride < peak.size(-1):
        prefix = torch.maximum(peak[..., stride:], peak[..., :-stride])
        peak = torch.cat((peak[..., :stride], prefix), -1)
        stride *= 2
    gain = (peak - peak[..., -1:]).exp_()
    weights = tiles.sub_(peak.unsqueeze(-1)).exp_()
    denominator = (weights.sum(-1) * gain).sum(-1, keepdim=True)
    scaled = weights.bfloat16().float().mul_(gain.unsqueeze(-1)).flatten(-2)
    return ((scaled @ value.flip(-2).float()) / denominator).bfloat16()


def convolution(layer, x):
    output = F.conv2d(
        x, layer.weight, None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    if layer.bias is not None:
        output = output + layer.bias[None, :, None, None]
    return output


def project(layer, x):
    width = {4096: 1408, 10240: 3456}[layer.in_features]
    total = None
    for block, weight in zip(
        x.split(width, -1), layer.weight.split(width, -1), strict=True
    ):
        part = F.linear(block.contiguous().float(), weight.contiguous().float())
        total = (part if total is None else total.float() + part).bfloat16()
    return total


def cached_positions(forward):
    previous = tables = None

    def positions(ids):
        nonlocal previous, tables
        coords = ids.cpu()
        if (
            previous is None
            or tables[0].device != ids.device
            or not torch.equal(previous, coords)
        ):
            tables = tuple(table.to(ids.device) for table in forward(coords))
            previous = coords.clone()
        return tables

    return positions


def prepare(pipe):
    for model in (pipe.controlnet, pipe.transformer):
        model.pos_embed.forward = cached_positions(model.pos_embed.forward)
        for layer in model.modules():
            if isinstance(layer, torch.nn.RMSNorm):
                eps = float(torch.tensor(layer.eps, dtype=torch.bfloat16))
                layer.forward = partial(rms_norm, layer, eps)
    for layer in pipe.vae.encoder.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.forward = partial(convolution, layer)
    for layer in pipe.text_encoder_2.modules():
        if isinstance(layer, torch.nn.Linear) and layer.out_features == 4096:
            layer.forward = partial(project, layer)
    # Give sequential offload its own CPU storage for each mapped parameter.
    for model in (
        pipe.text_encoder,
        pipe.text_encoder_2,
        pipe.vae,
        pipe.controlnet,
        pipe.transformer,
    ):
        for parameter in model.parameters():
            parameter.data = parameter.data.clone()


@torch.inference_mode()
def generate(components, prompt, *, seed, **sampling):
    pipe, condition = components
    generator = torch.Generator("mlu:0").manual_seed(seed)
    randn = torch.randn
    offset = 0

    def draw(*args, **kwargs):
        nonlocal offset
        native = randn(*args, **kwargs)
        if kwargs.get("generator") is not generator:
            return native
        # The VAE samples the condition first. The latent draw continues that stream.
        noise, offset = normal_noise(seed, native.numel(), offset, positive_radius=True)
        return torch.from_numpy(noise).reshape_as(native).bfloat16().to(native.device)

    with (
        patch.object(torch, "randn", draw),
        patch.object(F, "scaled_dot_product_attention", attention),
    ):
        output = pipe(
            prompt=prompt, control_image=condition, generator=generator, **sampling
        )
    return output.images[0].convert("RGB")


if __name__ == "__main__":
    sys.modules["apex"] = sys.modules["bitsandbytes"] = None
    configure()
    from tianyi.models.flux_union_pro_2_fp8 import infer

    run_cli(
        partial(infer.load_components, offload_device="mlu:0", prepare=prepare),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
