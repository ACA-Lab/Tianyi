"""Sample ruDALL-E's 8,192 image tokens in the A100 Philox order."""

import numpy as np

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_words


def exponential(seed, step):
    # Each vocabulary entry consumes the first word of its four-word Philox block.
    words = philox_words(seed, step, 8192)[0]
    uniform = words.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
    rates = -np.log(uniform.astype(np.float64)).astype(np.float32)
    rates[uniform >= np.float32(1 - 2**-24)] = np.float32(2**-24)
    return rates
