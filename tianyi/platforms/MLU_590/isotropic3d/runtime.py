"""Set up the single-device training loop for Isotropic3D."""

from importlib import import_module

import torch
import torch_mlu  # noqa: F401

from .backends import install_nerfacc
from .sampling import sampler


def prepare():
    install_nerfacc()
    import_module("threestudio")

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True


def seed_mlu(seed):
    torch.mlu.manual_seed_all(seed)
    sampler.seed = seed
    sampler.offset = 0
    # Load the guidance modules in the same order as the training config.
    import_module("xformers.ops")
    import_module("isotropic.ldm.interface")
    import_module("isotropic.ldm.modules.diffusionmodules.openaimodel")
    import_module("isotropic.ldm.models.autoencoder")
    import_module("isotropic.ldm.modules.encoders.modules")


def convolution(layer, inputs):
    output = layer._conv_forward(inputs, layer.weight, None)
    return output + layer.bias.to(output.dtype)[None, :, None, None]


def split_bias(encoder):
    from functools import partial

    # The reference rounds the convolution to FP16 before adding the bias.
    for layer in encoder.modules():
        if isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            layer.forward = partial(convolution, layer)
