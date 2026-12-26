"""Generate an image from an SDXL composition reference on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def initial_noise(randn, shape, *, generator, **kwargs):
    native = randn(shape, generator=generator, **kwargs)
    # FP32 rounds the scale and half-unit addition separately.
    x, y = philox_pair(generator.initial_seed(), 0, native.numel())
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = x.astype(np.float32) * scale + scale * np.float32(0.5)
    angle = y.astype(np.float32) * turn + turn * np.float32(0.5)
    noise = np.sqrt(np.float32(-2) * np.log(uniform)) * np.sin(angle)
    return torch.from_numpy(noise).view(shape).to(native.device)


def main():
    prepare_runtime()
    for name in ("bitsandbytes", "apex"):
        sys.modules[name] = None

    from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl

    from tianyi.models.ip_composition_adapter_sdxl.infer import generate, load_pipeline

    config = (
        Path(__file__).resolve().parents[3]
        / "models/ip_composition_adapter_sdxl/config.json"
    )
    draw = partial(initial_noise, pipeline_stable_diffusion_xl.randn_tensor)
    with patch.object(pipeline_stable_diffusion_xl, "randn_tensor", draw):
        run_cli(
            partial(load_pipeline, device="mlu:0"),
            partial(generate, device="mlu:0"),
            config,
            __doc__,
        )


if __name__ == "__main__":
    main()
