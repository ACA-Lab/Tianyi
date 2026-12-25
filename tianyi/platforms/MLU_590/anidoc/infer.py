"""Animate a reference drawing with AniDoc on MLU590."""

import sys
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as native_attention
from torch_mlu.utils.gpu_migration import migration  # noqa: F401

from tianyi.platforms.MLU_590.anidoc.reference import exact_gelu
from tianyi.platforms.MLU_590.precision import set_precision


def tf32(x):
    # Round the FP32 convolution inputs at the same boundary as SM80.
    return ((x.view(torch.int32) + 0x1000) & -0x2000).view(torch.float32)


def convolution(conv, *, transposed=False):
    @wraps(conv)
    def forward(input, weight, bias=None, *args, **kwargs):
        if input.device.type != "mlu":
            return conv(input, weight, bias, *args, **kwargs)
        if input.dtype == torch.float32:
            input, weight = tf32(input), tf32(weight)
        if transposed or bias is None:
            return conv(input, weight, bias, *args, **kwargs)
        # cuDNN adds the bias after rounding the convolution output.
        output = conv(input, weight, None, *args, **kwargs)
        return output.add_(bias.view(-1, *([1] * (weight.ndim - 2))))

    return forward


def attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    from flash_attn import flash_attn_func

    inputs = (query, key, value)
    unmasked = attn_mask is None and not (dropout_p or is_causal or kwargs)
    # The 512-wide VAE heads use native attention.
    fp16_mlu = query.dtype == torch.float16 and query.device.type == "mlu"
    if fp16_mlu and unmasked and query.size(-1) == 64:
        q, k, v = (t.transpose(1, 2).contiguous() for t in inputs)
        return flash_attn_func(q, k, v).transpose(1, 2)
    return native_attention(*inputs, attn_mask, dropout_p, is_causal, **kwargs)


def main():
    sys.modules["transformer_engine"] = None
    set_precision()
    from tianyi.models.anidoc.infer import main as animate

    with ExitStack() as stack:
        for name in ("conv2d", "conv3d"):
            stack.enter_context(patch.object(F, name, convolution(getattr(F, name))))
        transpose = convolution(F.conv_transpose2d, transposed=True)
        stack.enter_context(patch.object(F, "conv_transpose2d", transpose))
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", attention))
        stack.enter_context(patch.object(F, "gelu", exact_gelu))
        animate()


if __name__ == "__main__":
    main()
