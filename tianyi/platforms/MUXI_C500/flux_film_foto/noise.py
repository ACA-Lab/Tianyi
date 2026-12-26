"""Generate the BF16 initial latents for FLUX Film Foto on C500."""

import ctypes
import math

import numpy as np
import torch
from diffusers.utils.torch_utils import randn_tensor

from tianyi.platforms.MUXI_C500._philox import philox_words
from tianyi.platforms.MUXI_C500.ldm_text2im_large_256.noise import sine


def film_noise(shape, generator, device, dtype):
    offset = generator.get_offset()
    # Advance the device generator exactly as in the original FLUX pipeline.
    randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    x, y = philox_words(generator.initial_seed(), offset, math.prod(shape))
    uniform = (x.astype(np.float32) + 0.5) * np.float32(2**-32)
    step = float(np.float32(2 * np.pi / 2**32))
    phase = ((y.astype(np.float32).astype(np.float64) + 0.5) * step).astype(np.float32)
    wave = sine(phase)
    # The cubic approximation leaves a small residual at zero in the 23-bit phase.
    wave[np.abs(wave) < 2**-23] = 0

    # Preserve the scalar logf rounding before converting to BF16.
    logf = ctypes.CDLL("libm.so.6").logf
    logf.argtypes = [ctypes.c_float]
    logf.restype = ctypes.c_float
    radius = np.sqrt(-2 * np.fromiter(map(logf, uniform), np.float32, count=len(x)))
    noise = torch.from_numpy(radius * wave).reshape(shape)
    return noise.to(dtype=dtype).to(device=device)
