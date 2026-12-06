"""Reproduce the CUDA normal draw used for a single 512×512 SD-Turbo image."""

import numpy as np

from tianyi.platforms.MUXI_C500._philox import philox_words


def latent_noise(seed, offset):
    # The CUDA launch uses one output per thread from the first Box–Muller lane.
    x, y = philox_words(seed, offset, 4 * 64 * 64)

    scalar = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scalar + scalar / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return (radius * np.sin(angle)).reshape(1, 4, 64, 64)
