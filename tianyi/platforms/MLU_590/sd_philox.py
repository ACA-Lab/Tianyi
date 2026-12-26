"""Reconstruct SD latent draws with separate FP32 multiplies and adds."""

import inspect
from unittest.mock import patch

import numpy as np

from tianyi.models.text_to_image import generate_image
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair


def fp32_noise(seed, counter, count):
    x, y = philox_pair(seed, counter, count)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    # Round each product to FP32 before adding the half-step.
    radius = np.sqrt(-2 * np.log(x.astype(np.float32) * scale + scale / 2))
    angle = y.astype(np.float32) * turn + turn / 2
    return radius * np.sin(angle)


def generate(pipe, prompt, *, seed, **sampling):
    import torch

    module = inspect.getmodule(pipe.prepare_latents)
    randn = module.randn_tensor

    def draw(shape, **kwargs):
        native = randn(shape, **kwargs)
        values = fp32_noise(seed, 0, native.numel())
        noise = torch.from_numpy(values).to(dtype=native.dtype)
        return noise.reshape(shape).to(native.device)

    with patch.object(module, "randn_tensor", draw):
        return generate_image(pipe, prompt, seed=seed, **sampling)
