"""Draw SeedVR2 noise in tensor storage order, including channels-last latents."""

from tianyi.platforms.Ascend_910B.noise import PhiloxNoise

_noise: PhiloxNoise


def reset(seed):
    global _noise
    _noise = PhiloxNoise(seed)


def randn_like(x, dtype=None):
    order = sorted(range(x.ndim), key=x.stride, reverse=True)
    shape = [x.size(i) for i in order]
    values = _noise(shape, device=x.device, dtype=dtype or x.dtype)
    return values.permute([order.index(i) for i in range(x.ndim)])
