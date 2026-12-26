"""Configure each AlayaWorld worker before importing the author pipeline."""

import sys

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def configure_worker():
    set_precision()
    sys.modules["transformer_engine"] = None
    from diffusers.utils import import_utils
    from transformers.integrations import deepspeed

    deepspeed.is_deepspeed_available = lambda: False
    import_utils._xformers_available = False


def initial_noise(*shape, generator, device, dtype):
    # Advance the local generator once, then use the same first draw as A100.
    draw = torch.randn(*shape, generator=generator, device=device, dtype=dtype)
    values, _ = normal_noise(generator.initial_seed(), draw.numel())
    return torch.from_numpy(values).reshape(draw.shape).to(dtype).to(device)
