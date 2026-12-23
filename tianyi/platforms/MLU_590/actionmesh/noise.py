"""Draw TripoSG and ActionMesh latents in CUDA Philox thread order."""

from math import prod

import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def randn(shape, *, generator, device, dtype=torch.float32):
    count = prod(shape)
    counter = generator.get_offset() // 4
    noise = normal_noise(generator.initial_seed(), counter, count, round_words=True)
    # Each CUDA thread consumes four values per Philox round.
    threads = min((count + 255) // 256 * 256, 108 * 2048)
    rounds = (count + 4 * threads - 1) // (4 * threads)
    generator.set_offset(4 * (counter + rounds))
    return torch.from_numpy(noise).reshape(shape).to(device=device, dtype=dtype)
