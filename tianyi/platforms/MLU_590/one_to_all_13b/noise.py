"""Match the A100 Philox layout of the initial video latent."""

import numpy as np
import torch
from diffusers.utils.torch_utils import randn_tensor as native_randn

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_words, sine


def randn_tensor(shape, *, generator, device, dtype):
    # Advance the device generator as in the author pipeline.
    native = native_randn(shape, generator=generator, device=device, dtype=dtype)
    threads = min(108 * 2048, (native.numel() + 255) // 256 * 256)
    blocks = (native.numel() + 4 * threads - 1) // (4 * threads)
    samples = []
    for counter in range(blocks):
        x, y, z, w = philox_words(generator.initial_seed(), counter, threads)
        for magnitude, angle in ((x, y), (z, w)):
            uniform = (magnitude.astype(np.float32).astype(np.float64) + 0.5) * 2**-32
            radius = np.sqrt(-2 * np.log(uniform.astype(np.float32)))
            samples.append(radius * sine(angle, integer_bins=True))
            samples.append(radius * sine(angle, integer_bins=True, cosine=True))

    latent = torch.from_numpy(np.concatenate(samples)[: native.numel()])
    return latent.reshape(shape).to(dtype).to(device)
