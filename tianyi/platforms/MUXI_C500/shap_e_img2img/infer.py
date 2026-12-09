"""Render Shap-E turntable views from a reference image on MetaX C500."""

import numpy as np
import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.shap_e_img2img.infer import CONFIG, reconstruct
from tianyi.models.shap_e_img2img.infer import load_pipeline as load_shap_e
from tianyi.platforms.MUXI_C500._philox import philox_counters

A100_GRID_THREADS = 108 * 2048


def normal_pair(first, second):
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (first.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (second.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return radius * np.sin(angle), radius * np.cos(angle)


def initial_noise(seed, offset, shape):
    count = int(np.prod(shape))
    noise = np.empty(count, dtype=np.float32)
    size = A100_GRID_THREADS * 4
    for start in range(0, count, size):
        x, y, z, w = philox_counters(
            seed, offset + start // size * 4, A100_GRID_THREADS
        )
        tile = np.concatenate((*normal_pair(x, y), *normal_pair(z, w)))
        noise[start : start + size] = tile[: count - start]
    return noise.reshape(shape).astype(np.float16)


def load_pipeline(config):
    pipe = load_shap_e(config)
    prepare = pipe.prepare_latents

    def prepare_latents(shape, dtype, device, generator, latents, scheduler):
        if latents is None:
            offset = generator.get_offset()
            # Preserve the generator advance while matching the A100 normal4 layout.
            torch.randn(shape, device=device, dtype=dtype, generator=generator)
            noise = initial_noise(generator.initial_seed(), offset, shape)
            latents = torch.from_numpy(noise).to(device)
        return prepare(shape, dtype, device, generator, latents, scheduler)

    pipe.prepare_latents = prepare_latents
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, reconstruct, CONFIG, __doc__, prompt_required=False)
