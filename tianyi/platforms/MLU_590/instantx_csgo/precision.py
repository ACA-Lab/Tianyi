"""Preserve the FP16 rounding used by CSGO's CLIP encoders and ControlNet."""

import sys
from functools import partial
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import initial_noise
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.kohaku_xl_epsilon import tables
from tianyi.platforms.MLU_590.kohaku_xl_epsilon.precision import (
    attention,
    gelu,
    layer_norm,
    split_linear,
)
from tianyi.platforms.MLU_590.sdxl_precision import convolve


def vision_projection(layer, x):
    # The BigG output projection stores each running sum in FP16.
    total = None
    inputs = x.split(2752, dim=-1)
    weights = layer.weight.split(2752, dim=-1)
    for index, (part, weight) in enumerate(zip(inputs, weights, strict=True)):
        value = F.linear(part.contiguous().float(), weight.contiguous().float())
        if total is not None:
            value = value + total.float()
        if index == 2:
            value = value + layer.bias.float()
        total = value.half()
    return total


def tiled_attention(native, query, key, value, *args, **kwargs):
    if (
        query.ndim != 4
        or query.shape[0] != 2
        or query.shape[-1] != 64
        or key.shape[-2] not in (4, 32, 77, 1024, 4096)
    ):
        return native(query, key, value, *args, **kwargs)
    if key.shape[-2] <= 77:
        return attention(native, query, key, value, *args, **kwargs)
    # Bound self-attention memory without splitting the key reduction.
    chunks = [
        attention(native, part, key, value, *args, **kwargs)
        for part in query.split(1024, dim=-2)
    ]
    return torch.cat(chunks, dim=-2)


def prepare_latents(pipe, prepare, *args, **kwargs):
    # Only the initial draw uses the CUDA noise stream. Euler has zero churn.
    module = sys.modules[prepare.__module__]
    sigma = pipe.scheduler.init_noise_sigma.half()
    with (
        patch.object(module, "randn_tensor", initial_noise),
        patch.object(type(pipe.scheduler), "init_noise_sigma", sigma),
    ):
        return prepare(*args, **kwargs)


def conv_with_bias(layer, x, scale=1.0):
    # Diffusers 0.25 passes scale to LoRACompatibleConv even without a LoRA.
    return convolve(layer, x)


def configure(model):
    pipe = model.pipe
    pipe.prepare_latents = partial(prepare_latents, pipe, pipe.prepare_latents)
    roots = tables.load(tables.RSQRT, torch.int32, model.device)
    activation = partial(gelu, tables.load(tables.GELU, torch.float16, model.device))
    vision = model.image_encoder.vision_model
    vision.pre_layrnorm.forward = partial(layer_norm, roots, vision.pre_layrnorm)
    for block in vision.encoder.layers:
        for layer in (block.layer_norm1, block.layer_norm2):
            layer.forward = partial(layer_norm, roots, layer)
        block.mlp.activation_fn.forward = activation
        block.mlp.fc2.forward = partial(vision_projection, block.mlp.fc2)

    encoder = pipe.text_encoder_2.text_model.encoder
    for block in encoder.layers:
        block.mlp.activation_fn.forward = activation
    for network, width in ((encoder, 1280), (pipe.unet, 640)):
        for layer in network.modules():
            if isinstance(layer, nn.LayerNorm) and layer.normalized_shape == (width,):
                layer.forward = partial(layer_norm, roots, layer)
    for network in (pipe.text_encoder, pipe.text_encoder_2):
        for layer in network.modules():
            if isinstance(layer, nn.Linear):
                layer.forward = partial(split_linear, layer, layer.forward)
    for network in (pipe.unet, pipe.controlnet, pipe.vae):
        use_centered_group_norm(network, compensate=True)
    for network in (pipe.unet, pipe.controlnet):
        for layer in network.modules():
            if isinstance(layer, nn.Conv2d) and layer.bias is not None:
                layer.forward = partial(conv_with_bias, layer)
