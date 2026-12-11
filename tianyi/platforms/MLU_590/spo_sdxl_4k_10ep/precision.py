"""Match the archived FP16 projection and attention rounding for SPO SDXL."""

from functools import partial
from math import ceil

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.vae_efficient_attention import vae_attention

# Flattened rows, input channels, output channels, and bias presence.
PARTITIONS = {
    (77, 768, 768, True): 3,
    (77, 3072, 768, True): 7,
    (77, 5120, 1280, True): 3,
    (2, 320, 1280, True): 3,
    (154, 2048, 640, False): 7,
}


@triton.jit
def _serial_ff1(
    X,
    W,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PART: tl.constexpr,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 32,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    first = tl.zeros((BM, BN), tl.float32)
    for block in range(PART // BK):
        k = block * BK + inner
        x = tl.load(X + row[:, None] * K + k[None, :], row[:, None] < M, 0)
        w = tl.load(W + col[None, :] * K + k[:, None], col[None, :] < N, 0)
        first = tl.dot(x, w, first, out_dtype=tl.float32)
    stored = first.to(tl.float16).to(tl.float32)
    second = tl.zeros((BM, BN), tl.float32)
    for block in range(PART // BK):
        k = PART + block * BK + inner
        x = tl.load(X + row[:, None] * K + k[None, :], row[:, None] < M, 0)
        w = tl.load(W + col[None, :] * K + k[:, None], col[None, :] < N, 0)
        second = tl.dot(x, w, second, out_dtype=tl.float32)
    bias = tl.load(B + col, col < N, 0).to(tl.float32)
    result = (second + bias[None, :]) + stored
    tl.store(
        Y + row[:, None] * N + col[None, :],
        result.to(tl.float16),
        (row[:, None] < M) & (col[None, :] < N),
    )


def _linear(module, original, separate_bias, feed_forward, value):
    inputs = value.shape[-1]
    key = (
        value.numel() // inputs,
        inputs,
        module.out_features,
        module.bias is not None,
    )
    if feed_forward and key == (512, 1280, 10240, True):
        result = value.new_empty((*value.shape[:-1], module.out_features))
        _serial_ff1[(8, 160)](
            value.contiguous(),
            module.weight.contiguous(),
            module.bias.contiguous(),
            result,
            512,
            10240,
            1280,
            640,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
        return result
    if partitions := PARTITIONS.get(key):
        block = ceil(inputs / partitions / 64) * 64
        parts = [
            F.linear(
                value[..., start : start + block],
                module.weight[:, start : start + block],
            )
            for start in range(0, inputs, block)
        ]
        result = parts[0].float()
        for item in parts[1:]:
            result = result + item.float()
        result = result.half()
        if module.bias is not None:
            result = result + module.bias
        return result
    if separate_bias and module.bias is not None:
        return F.linear(value, module.weight) + module.bias
    return original(value)


def _convolution(module, value):
    return module._conv_forward(value, module.weight, None) + module.bias.reshape(
        1, -1, 1, 1
    )


def use_spo_precision(pipe):
    from diffusers.models.transformers.transformer_2d import Transformer2DModel

    separate_bias = {
        layer.proj_in
        for layer in pipe.unet.modules()
        if isinstance(layer, Transformer2DModel) and layer.use_linear_projection
    }
    separate_bias.update(
        layer
        for name, layer in pipe.vae.named_modules()
        if name.endswith(("to_q", "to_k", "to_v"))
        and isinstance(layer, torch.nn.Linear)
    )
    for component in (pipe.text_encoder, pipe.text_encoder_2, pipe.unet, pipe.vae):
        for name, module in component.named_modules():
            if isinstance(module, torch.nn.Linear):
                module.forward = partial(
                    _linear,
                    module,
                    module.forward,
                    module in separate_bias,
                    component is pipe.unet and name.endswith(".ff.net.0.proj"),
                )
            if isinstance(module, torch.nn.Conv2d) and module.bias is not None:
                module.forward = partial(_convolution, module)
    use_fp16_group_norm(pipe.unet, dimensions=(3, 4))
    use_fp16_group_norm(pipe.vae, dimensions=(3, 4))


def attention(native, q, k, v, *args, **kwargs):
    if q.shape == k.shape == v.shape == (1, 1, 4096, 512):
        return vae_attention(q, k, v, *args, **kwargs)
    # In the fixed GenEval preset only the denoiser packs two CFG branches.
    backend = (
        SDPBackend.FLASH_ATTENTION
        if q.shape[0] == 2
        else SDPBackend.EFFICIENT_ATTENTION
    )
    with sdpa_kernel(backend):
        return native(q, k, v, *args, **kwargs)
