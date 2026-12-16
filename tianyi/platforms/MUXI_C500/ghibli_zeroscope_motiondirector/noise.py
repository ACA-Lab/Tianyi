"""Generate the FP16 noise mixed with the inverted MotionDirector latent."""

import ctypes

import numpy as np

from tianyi.platforms.MUXI_C500._philox import philox_words
from tianyi.platforms.MUXI_C500.ldm_text2im_large_256.noise import sine


def video_noise(seed):
    # The A100 fills the first 108 × 2048 lanes, then uses their cosine samples.
    x, y = philox_words(seed, 0, 108 * 2048)
    uniform = ((x.astype(np.float32).astype(np.float64) + 0.5) * 2**-32).astype(
        np.float32
    )
    step = float(np.float32(2 * np.pi / 2**32))
    phase = ((y.astype(np.float32).astype(np.float64) + 0.5) * step).astype(np.float32)

    # The scalar logf rounding affects the final half-precision samples.
    logf = ctypes.CDLL("libm.so.6").logf
    logf.argtypes = [ctypes.c_float]
    logf.restype = ctypes.c_float
    radius = np.sqrt(-2 * np.fromiter(map(logf, uniform), np.float32, count=len(x)))
    values = np.concatenate([radius * sine(phase, turn) for turn in (0, 1)])
    frames = values[: 16 * 4 * 64 * 64].reshape(1, 16, 4, 64, 64)
    return frames.transpose(0, 2, 1, 3, 4).astype(np.float16, order="C")
