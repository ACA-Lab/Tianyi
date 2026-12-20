"""Keep the FP16 rounding boundaries of the U-Net and VAE decoder."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.dreammat.layers import convolution
from tianyi.platforms.MLU_590.trinart_cuda_successor.infer import group_norm


def conv3x3(layer, x):
    patches = F.unfold(x, 3, padding=layer.padding, stride=layer.stride)
    weight = layer.weight.flatten(1)
    out = F.linear(patches.transpose(1, 2).float(), weight.float()).half()
    height = (x.size(2) + 2 * layer.padding[0] - 3) // layer.stride[0] + 1
    return (
        (out + layer.bias)
        .transpose(1, 2)
        .reshape(len(x), len(weight), height, -1)
        .contiguous()
    )


def split_linear(layer, width, x):
    parts = zip(x.split(width, -1), layer.weight.split(width, -1), strict=True)
    out = sum(F.linear(a.float(), w.float()).half().float() for a, w in parts)
    return out.half() if layer.bias is None else out.half() + layer.bias


def feed_forward(layer, x):
    # Only the first half of this projection is rounded before accumulation.
    left, right = x.chunk(2, dim=-1)
    a, b = layer.weight.chunk(2, dim=-1)
    out = F.linear(left.float(), a.float()).half().float()
    return (out + F.linear(right.float(), b.float()) + layer.bias.float()).half()


def install(pipe):
    for module in (pipe.unet, pipe.vae.decoder, pipe.vae.post_quant_conv):
        for layer in module.modules():
            if isinstance(layer, torch.nn.GroupNorm):
                layer.forward = partial(group_norm, layer, on_cpu=False)
            elif isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
                use_patches = module is pipe.unet and layer.kernel_size == (3, 3)
                layer.forward = partial(conv3x3 if use_patches else convolution, layer)

    for name, layer in pipe.unet.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        if name.endswith((".attn2.to_k", ".attn2.to_v")) and layer.out_features == 320:
            layer.forward = partial(split_linear, layer, 128)
        elif (
            name.endswith(".ff.net.0.proj")
            and layer.in_features == 1280
            and not name.startswith("mid_block.")
        ):
            layer.forward = partial(feed_forward, layer)
        elif (
            name.startswith("mid_block.")
            and name.endswith(".ff.net.2")
            and layer.in_features == 5120
        ):
            layer.forward = partial(split_linear, layer, 1728)
