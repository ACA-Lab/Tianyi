"""Match the input convolution and first latent draw for video transformers."""

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def patch_embedding(layer, x):
    # Round the convolution to BF16 before adding the learned bias.
    y = F.conv3d(
        x, layer.weight, None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return y + layer.bias.view(1, -1, 1, 1, 1)


def initial_noise(shape, *, generator, device, dtype):
    from diffusers.utils.torch_utils import randn_tensor

    native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    if isinstance(generator, list):
        (generator,) = generator
    noise, _ = normal_noise(generator.initial_seed(), native.numel())
    if dtype == torch.float16:
        noise = noise.astype("float16")
    return torch.from_numpy(noise).reshape(shape).to(device=device, dtype=dtype)
