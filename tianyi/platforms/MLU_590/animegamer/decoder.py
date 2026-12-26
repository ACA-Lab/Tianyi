"""Match the SAT decoder's noise stream and convolution rounding."""

from functools import wraps

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise


class SamplerNoise:
    def __init__(self):
        self.offset = 0

    def __call__(self, x):
        # Keep the device generator in step with the original sampler.
        torch.randn_like(x)
        values, self.offset = normal_noise(
            torch.mlu.initial_seed(), x.numel(), self.offset
        )
        values += 0.0
        return torch.from_numpy(values).view_as(x).to(x.device)


def add_bias_after_conv(conv):
    @wraps(conv)
    def apply(input, weight, bias=None, *args, **kwargs):
        if bias is None or input.dtype != torch.float16:
            return conv(input, weight, bias, *args, **kwargs)
        if not (weight.dtype == bias.dtype == input.dtype):
            return conv(input, weight, bias, *args, **kwargs)

        # cuDNN rounds the convolution to FP16 before adding the channel bias.
        out = conv(input, weight, None, *args, **kwargs)
        return out.add_(bias.view(-1, *([1] * (weight.ndim - 2))))

    return apply


def prepare_convolutions():
    F.conv2d = add_bias_after_conv(F.conv2d)
    F.conv3d = add_bias_after_conv(F.conv3d)
