"""Generate a 512-pixel image with Nitro-E on MLU590."""

from pathlib import Path

import numpy as np
import torch

from tianyi.models.nitro_e.infer import load_pipeline as load_nitro_e
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).parents[3] / "models" / "nitro_e" / "config.json"


def load_pipeline(config):
    set_precision()
    return load_nitro_e(config, device="mlu:0")


def initial_latents(seed):
    # One first Philox sample per CUDA thread for the 8192 latent elements.
    shape = (1, 32, 16, 16)
    count = 32 * 16 * 16
    mask = 0xFFFFFFFF
    c0 = c1 = c3 = np.zeros(count, dtype=np.uint64)
    c2 = np.arange(count, dtype=np.uint64)
    k0, k1 = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        low = c0 * 0xD2511F53
        high = c2 * 0xCD9E8D57
        c0, c1 = (high >> 32) ^ c1 ^ k0, high & mask
        c2, c3 = (low >> 32) ^ c3 ^ k1, low & mask
        k0 = (k0 + 0x9E3779B9) & mask
        k1 = (k1 + 0xBB67AE85) & mask

    # Box-Muller converts the first two integers of each subsequence.
    scale = np.float32(2**-32)
    phase_scale = np.float32(2 * np.pi * scale)
    radius = np.sqrt(-2 * np.log(c0.astype(np.float32) * scale + scale / 2))
    phase = (
        c1.astype(np.float32).astype(np.float64) * phase_scale + phase_scale / 2
    ).astype(np.float32)
    noise = radius * np.sin(phase)
    return torch.from_numpy(noise.reshape(shape)).to(torch.bfloat16)


@torch.inference_mode()
def generate(pipe, prompt, *, seed, **sampling):
    return pipe(prompt=prompt, latents=initial_latents(seed), **sampling).images[0]


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
