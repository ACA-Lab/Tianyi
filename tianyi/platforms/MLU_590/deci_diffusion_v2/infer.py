"""Run DeciDiffusion v2.0 on MLU590."""

import sys
from types import MethodType

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def convolve(layer, x, scale=1.0):
    # Match cuDNN's FP16 rounding before the per-channel bias addition.
    output = layer._conv_forward(x, layer.weight, None)
    return output + layer.bias[None, :, None, None]


def load_mlu(config):
    from tianyi.models.deci_diffusion_v2.infer import load_pipeline

    set_precision()
    pipe = load_pipeline(config, device="mlu:0")
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            layer.forward = MethodType(convolve, layer)
    return pipe


if __name__ == "__main__":
    # Use native PyTorch attention without DeepSpeed or xFormers.
    sys.modules.update(deepspeed=None, xformers=None)
    from tianyi.models.deci_diffusion_v2.infer import CONFIG

    run_cli(load_mlu, CONFIG, __doc__)
