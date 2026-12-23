"""Match SD 2.1 projection order and DDIM rounding on C500."""

from functools import partial

import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500._fp32_conv2d import _SD15_FP32_CONVOLUTIONS
from tianyi.platforms.MUXI_C500.photomaker_v2 import (
    attention,
    normalization,
    projections,
)
from tianyi.platforms.MUXI_C500.photomaker_v2.operators import project, tables


def encode_text(model):
    projections.clip(model.encoder, projections.paired, projections.rounded(1408))
    gelu = attention.activation("gelu16")
    for layer in model.encoder.layers:
        attn = layer.self_attn
        attn.forward = partial(attention.encoder_attention, attn, False)
        layer.mlp.activation_fn.forward = gelu
    for layer in model.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(
                normalization.apply, w=layer.weight, b=layer.bias, e=layer.eps
            )


def bind_convolution(layer, name):
    channels = layer.in_channels
    block, parts = (64, 1) if name == "down_blocks.2.resnets.0.conv1" else (32, 5)
    low_resolution = name.startswith(
        ("mid_block.", "down_blocks.3.", "up_blocks.0.resnets.")
    )
    # The 8x8 path consumes the last group immediately after the first.
    indices = torch.arange(channels * 9, device=layer.weight.device)
    indices = indices.view(-1, block, 9).transpose(1, 2).reshape(-1, parts, block * 9)
    if low_resolution and channels == 1280:
        indices = indices[:, [0, 4, 1, 2, 3]]
    groups = indices.transpose(0, 1).reshape(parts, -1).unbind()
    weights = [layer.weight.flatten(1).index_select(1, group) for group in groups]

    def conv(x):
        stride = layer.stride[0]
        b, _, h, w = x.shape
        columns = F.unfold(x.float(), 3, padding=1, stride=stride).half()
        patches = columns.transpose(1, 2).reshape(-1, channels * 9)
        terms = (
            project(patches.index_select(1, idx), weight)
            for idx, weight in zip(groups, weights)
        )
        y = sum(terms).half() + layer.bias
        return y.view(b, h // stride, w // stride, -1).permute(0, 3, 1, 2).contiguous()

    layer.forward = conv


def output_conv(layer, x):
    def pack(t):
        return t.reshape(-1, 10, 32, 9).transpose(2, 3).reshape(-1, 2880)

    a = pack(F.unfold(x, 3, padding=1).transpose(1, 2))
    y = a @ pack(layer.weight).T + layer.bias
    return y.view(x.size(0), 64, 64, 4).permute(0, 3, 1, 2).contiguous()


def context_projection(x, weight, bias):
    return sum(projections.lanes(x, weight)).half()


def ddim_step(scheduler, v, timestep, sample, **kwargs):
    # DDIM v-prediction rounds each scaled term before the FP16 addition.
    def scale(root, x):
        return (root.to(x.device) * x.float()).half()

    i = int(timestep)
    a = scheduler.alphas_cumprod[i]
    stride = scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    b = (
        scheduler.alphas_cumprod[i - stride]
        if i >= stride
        else scheduler.final_alpha_cumprod
    )
    # Match the A100 CPU square roots before scaling the FP16 latents.
    values = torch.stack((a, 1 - a, b, 1 - b))
    index = (values.view(torch.int32) - (127 << 23)) & 0xFFFFFF
    roots = values.double().sqrt().float()
    roots.view(torch.int32).add_(tables()["sqrt"][index.long()])
    alpha, sigma, previous_alpha, previous_sigma = roots
    x0 = scale(alpha, sample) - scale(sigma, v)
    eps = scale(alpha, v) + scale(sigma, sample)
    return (scale(previous_alpha, x0) + scale(previous_sigma, eps),)


def install(net):
    for name in _SD15_FP32_CONVOLUTIONS:
        if name != "conv_out":
            bind_convolution(net.get_submodule(name), name)
    net.conv_out.forward = partial(output_conv, net.conv_out)
    for name, layer in net.named_modules():
        if name.endswith(("attn2.to_k", "attn2.to_v")):
            projections.bind(layer, context_projection)
