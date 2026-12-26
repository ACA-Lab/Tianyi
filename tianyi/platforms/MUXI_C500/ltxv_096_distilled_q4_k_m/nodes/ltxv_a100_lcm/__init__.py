"""Use the A100 Philox stream for LTXV's LCM follow-up draws."""

from functools import wraps

import numpy as np
import torch
from comfy.k_diffusion import sampling

from tianyi.platforms.MUXI_C500._philox import philox_counters

NODE_CLASS_MAPPINGS = {}
sample_lcm = sampling.sample_lcm


def normal4(seed, offset, count, threads):
    values = np.empty(count, dtype=np.float32)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    for index, start in enumerate(range(0, count, threads * 4)):
        words = np.asarray(
            philox_counters(seed, offset + index * 4, threads), dtype=np.float32
        )
        uniform = words[::2] * scale + scale / np.float32(2)
        angle = words[1::2] * turn + turn / np.float32(2)
        radius = np.sqrt(-np.float32(2) * np.log(uniform))
        tile = np.empty_like(words)
        tile[::2] = np.sin(angle) * radius
        tile[1::2] = np.cos(angle) * radius
        values[start : start + tile.size] = tile.reshape(-1)[: count - start]
    return values


def a100_noise_sampler(latents, seed):
    count = latents.numel()
    # CUDA normal4 launches 256 threads per block and up to 2048 per A100 SM.
    threads = min((count + 255) // 256 * 256, 108 * 2048)
    span = 4 * ((count + threads * 4 - 1) // (threads * 4))
    offset = 0

    def draw(_sigma, _sigma_next):
        nonlocal offset
        values = normal4(seed, offset, count, threads)
        offset += span
        return torch.from_numpy(values.reshape(latents.shape)).to(latents)

    return draw


@wraps(sample_lcm)
def sample_lcm_with_a100_noise(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    noise_sampler=None,
    **kwargs,
):
    seed = (extra_args or {}).get("seed")
    if x.is_cuda and seed is not None and noise_sampler is None:
        noise_sampler = a100_noise_sampler(x, seed)
    return sample_lcm(
        model,
        x,
        sigmas,
        extra_args=extra_args,
        callback=callback,
        disable=disable,
        noise_sampler=noise_sampler,
        **kwargs,
    )


sampling.sample_lcm = sample_lcm_with_a100_noise
