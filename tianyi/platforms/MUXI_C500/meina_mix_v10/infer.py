"""Generate MeinaMix V10 images with KDPM2 ancestral sampling on MetaX C500."""

import ctypes
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from diffusers.schedulers import scheduling_k_dpm_2_ancestral_discrete
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.meina_mix_v10 import infer
from tianyi.platforms.MUXI_C500._philox import philox_words
from tianyi.platforms.MUXI_C500._sd15_projections import use_spatial_projections
from tianyi.platforms.MUXI_C500.ldm_text2im_large_256.noise import sine


def draw_noise(shape, generator, device, dtype):
    # The initial latent and ancestral steps advance one shared CUDA generator.
    offset = generator.get_offset()
    sample = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    x, y = philox_words(generator.initial_seed(), offset, sample.numel())
    uniform = (x.astype(np.float32) + 0.5) * np.float32(2**-32)
    step = float(np.float32(2 * np.pi / 2**32))
    phase = ((y.astype(np.float32).astype(np.float64) + 0.5) * step).astype(np.float32)

    # The V10 sampler rounds log2f before multiplying by log(2).
    log2f = ctypes.CDLL("libm.so.6").log2f
    log2f.argtypes = [ctypes.c_float]
    log2f.restype = ctypes.c_float
    logs = np.fromiter(map(log2f, uniform), np.float32, count=len(x))
    radius = np.sqrt(-2 * logs * np.float32(np.log(2)))
    values = (radius * sine(phase)).astype(np.float16)
    return sample.copy_(torch.from_numpy(values).view_as(sample))


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    use_spatial_projections(pipe.unet)
    return pipe


if __name__ == "__main__":
    with (
        patch.object(pipeline_stable_diffusion, "randn_tensor", draw_noise),
        patch.object(scheduling_k_dpm_2_ancestral_discrete, "randn_tensor", draw_noise),
    ):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
