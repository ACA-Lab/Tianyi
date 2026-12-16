"""Keep ComfyUI's CPU initial noise and match the FP32 Euler ancestral draws."""

import ctypes
from functools import wraps

import numpy as np
import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair, sine

logf = ctypes.CDLL("libm.so.6").logf
logf.argtypes = [ctypes.c_float]
logf.restype = ctypes.c_float


def draw_noise(seed, step, size):
    x, y = philox_pair(seed, step, size)
    uniform = (x.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    logs = np.fromiter((logf(float(v)) for v in uniform), np.float32, count=size)
    return np.sqrt(-2 * logs) * sine(y, integer_bins=True)


def prepare():
    import comfy.model_management as management
    from comfy.k_diffusion import sampling

    use_bf16 = management.should_use_bf16
    sampler = sampling.default_noise_sampler

    @wraps(use_bf16)
    def should_use_bf16(device=None, *args, **kwargs):
        target = device if device is not None else management.get_torch_device()
        if torch.device(target).type == "mlu":
            return torch.mlu.is_bf16_supported()
        return use_bf16(device, *args, **kwargs)

    @wraps(sampler)
    def ancestral(x, seed=None):
        native = sampler(x, seed=seed)
        step = 0

        def draw(sigma, sigma_next):
            nonlocal step
            native(sigma, sigma_next)
            noise = draw_noise(seed, step, x.numel())
            step += 1
            return torch.from_numpy(noise).reshape_as(x).to(x.device)

        return draw

    management.should_use_bf16 = should_use_bf16
    sampling.default_noise_sampler = ancestral


if __name__ == "__main__":
    from tianyi.platforms.MLU_590.comfy_z_image_server import run

    run(prepare)
