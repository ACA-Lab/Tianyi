"""Generate an SDXL image from a prompt and scribble on MetaX C500."""

import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.sdxl_controlnet import load_archive_pipeline as load_controlnet
from tianyi.models.xinsir_scribble_sdxl import infer
from tianyi.platforms.MUXI_C500.clip_norm import clip_layer_norm
from tianyi.platforms.MUXI_C500.scaled_linear import ScheduleAlphas


def control_input(layer, x):
    y = F.conv2d(
        x.float(), layer.weight.float(), stride=layer.stride, padding=layer.padding
    )
    return y.half() + layer.bias.view(1, -1, 1, 1)


def unet_conv(layer, x, *, channel_block, fp16_reduction):
    # Pack the 3 × 3 kernel and each input patch in the same channel order.
    channels = x.shape[1]

    def pack(tensor):
        blocks = tensor.reshape(-1, channels // channel_block, channel_block, 9)
        return blocks.transpose(2, 3).reshape(-1, channels * 9)

    patches = (
        F.unfold(x, 3, padding=1, stride=layer.stride).transpose(1, 2).contiguous()
    )
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_reduced_precision_reduction
    try:
        matmul.allow_fp16_reduced_precision_reduction = fp16_reduction
        projected = F.linear(pack(patches), pack(layer.weight))
    finally:
        matmul.allow_fp16_reduced_precision_reduction = previous
    height = (x.shape[2] - 1) // layer.stride[0] + 1
    width = (x.shape[3] - 1) // layer.stride[1] + 1
    result = projected.view(len(x), height, width, -1).permute(0, 3, 1, 2)
    return result.contiguous() + layer.bias.view(1, -1, 1, 1)


def group_norm(layer, x):
    groups = layer.num_groups
    values = x.float().reshape(len(x), groups, x.shape[1] // groups, -1)
    mean = values.mean((2, 3), keepdim=True).half().float()
    variance = values.var((2, 3), correction=0, keepdim=True)
    inv_std = (variance + layer.eps).rsqrt().half().float()
    scale = inv_std * layer.weight.float().view(1, groups, -1, 1)
    bias = layer.bias.float().view(1, groups, -1, 1) - scale * mean
    # Round once to FP32 after the affine multiply and add.
    result = values.double() * scale.double() + bias.double()
    return result.float().half().view_as(x).contiguous()


def control_forward(forward, *args, **kwargs):
    sdpa = F.scaled_dot_product_attention

    def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **options):
        if (
            q.shape != k.shape
            or attn_mask is not None
            or dropout_p
            or is_causal
            or options
        ):
            return sdpa(q, k, v, attn_mask, dropout_p, is_causal, **options)
        keys = k.float().transpose(-1, -2)
        values = v.float()
        scale = q.shape[-1] ** -0.5
        chunks = []
        for query in q.split(256, dim=-2):
            weights = ((query.float() @ keys) * scale).softmax(-1)
            if q.shape[-2] == 4096:
                weights = weights.half().float()
            chunks.append(weights @ values)
        return torch.cat(chunks, dim=-2).to(q.dtype)

    with patch.object(F, "scaled_dot_product_attention", attention):
        return forward(*args, **kwargs)


def load_pipeline(config):
    pipe = load_controlnet(config)
    scheduler = pipe.scheduler
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.as_subclass(ScheduleAlphas)
    control = pipe.controlnet
    for layer in (control.conv_in, control.controlnet_cond_embedding.conv_in):
        layer.forward = partial(control_input, layer)
    control.forward = partial(control_forward, control.forward)

    settings = json.loads(
        Path(__file__).with_name("unet_convolutions.json").read_text()
    )
    for name, options in settings.items():
        layer = pipe.unet.get_submodule(name)
        layer.forward = partial(unet_conv, layer, **options)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
    for layer in pipe.text_encoder_2.text_model.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
