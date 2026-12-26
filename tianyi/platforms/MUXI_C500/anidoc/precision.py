"""Match convolution and activation rounding in AniDoc's two precision modes."""

from contextlib import contextmanager
from functools import lru_cache, partial, wraps
from unittest.mock import patch

import torch
import torch.nn.functional as F


def tf32(x):
    return ((x.view(torch.int32) + 0x1000) & -0x2000).view(torch.float32)


def convolution(conv, dtype=torch.float32):
    @wraps(conv)
    def forward(input, weight, bias=None, *args, **kwargs):
        if not input.is_cuda or input.dtype != dtype:
            return conv(input, weight, bias, *args, **kwargs)
        if dtype == torch.float32:
            input, weight = tf32(input), tf32(weight)
            if conv.__name__ == "conv_transpose2d":
                return conv(input, weight, bias, *args, **kwargs)
        out = conv(input, weight, None, *args, **kwargs)
        if bias is not None:
            out.add_(bias.view(-1, *([1] * (weight.ndim - 2))))
        return out

    return forward


@contextmanager
def convolution_layout():
    with (
        patch.object(F, "conv1d", convolution(F.conv1d)),
        patch.object(F, "conv2d", convolution(F.conv2d)),
        patch.object(F, "conv3d", convolution(F.conv3d)),
        patch.object(F, "conv_transpose2d", convolution(F.conv_transpose2d)),
    ):
        yield


def project(layer, x):
    patches = F.unfold(tf32(x), kernel_size=3, padding=1)
    weights = tf32(layer.weight).flatten(1)
    out = F.linear(patches.transpose(1, 2), weights)
    out = out.transpose(1, 2).reshape(x.size(0), -1, *x.shape[2:]).contiguous()
    return out.add_(layer.bias[:, None, None])


def configure_encoder(pipe):
    original = pipe._encode_vae_image
    last = pipe.vae.encoder.conv_out

    def encode(image, *args, **kwargs):
        norm = F.group_norm

        def contiguous_norm(input, *args, **kwargs):
            return norm(input.contiguous(), *args, **kwargs)

        with (
            torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=False,
                deterministic=True,
                allow_tf32=torch.backends.cudnn.allow_tf32,
            ),
            patch.object(F, "group_norm", contiguous_norm),
            patch.object(last, "forward", partial(project, last)),
        ):
            return original(image, *args, **kwargs)

    pipe._encode_vae_image = encode


@lru_cache(maxsize=1)
def tables(device):
    return torch.load(
        "/opt/tianyi/anidoc/activations.pt", map_location=device, weights_only=True
    )


def lookup(name, x):
    # Every FP16 bit pattern indexes its PyTorch 2.6 result.
    indices = x.view(torch.int16).reshape(-1).int() + 32768
    return tables(x.device)[name].index_select(0, indices).view(x.shape)


@contextmanager
def diffusion():
    gelu, silu, sigmoid, group_norm = F.gelu, F.silu, torch.sigmoid, F.group_norm

    def gelu_half(input, *, approximate="none"):
        if input.is_cuda and input.dtype == torch.float16 and approximate == "none":
            return lookup("gelu", input)
        return gelu(input, approximate=approximate)

    def silu_half(input, inplace=False):
        if input.is_cuda and input.dtype == torch.float16:
            result = lookup("silu", input)
            return input.copy_(result) if inplace else result
        return silu(input, inplace=inplace)

    def sigmoid_half(input, *, out=None):
        if input.is_cuda and input.dtype == torch.float16 and out is None:
            return lookup("sigmoid", input)
        return sigmoid(input, out=out)

    def norm(input, num_groups, weight=None, bias=None, eps=1e-5):
        if input.dtype == torch.float16:
            eps = torch.tensor(eps, dtype=torch.float16, device="cpu").item()
        return group_norm(input, num_groups, weight, bias, eps)

    with (
        patch.object(F, "conv2d", convolution(F.conv2d, torch.float16)),
        patch.object(F, "conv3d", convolution(F.conv3d, torch.float16)),
        patch.object(F, "gelu", gelu_half),
        patch.object(F, "silu", silu_half),
        patch.object(torch, "sigmoid", sigmoid_half),
        patch.object(F, "group_norm", norm),
    ):
        yield
