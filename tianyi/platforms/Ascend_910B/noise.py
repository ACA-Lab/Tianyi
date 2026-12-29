"""Reproduce CUDA Philox thread layout and normal draws on the host."""

import math
from functools import partial

import numpy as np


def _philox(seed, count, counter):
    return philox_words(seed, np.arange(count, dtype=np.uint64), counter)


def philox_words(seed, columns, counter):
    """Return Philox words for the requested CUDA thread indices."""
    z = np.asarray(columns, dtype=np.uint64)
    x = np.full_like(z, counter)
    y = w = np.zeros_like(z)
    mask = (1 << 32) - 1
    key_x, key_y = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key_x, right & mask
        z, w = (left >> 32) ^ w ^ key_y, left & mask
        key_x = (key_x + 0x9E3779B9) & mask
        key_y = (key_y + 0xBB67AE85) & mask
    return x, y, z, w


def philox_pair(seed, count, counter=0):
    x, y, _, _ = _philox(seed, count, counter)
    # cuRAND rounds each unsigned word to float before scaling.
    return x.astype(np.float32), y.astype(np.float32)


def normal_noise(seed, count):
    x, y = philox_pair(seed, count)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return radius * np.sin(angle)


def initial_noise(seed, height=512, width=512, *, channels=4, scale=8, dtype=None):
    import torch

    shape = (1, channels, height // scale, width // scale)

    # SD 1.5 rounds the uniform draws to FP32 before the Box-Muller transform.
    x, y = philox_pair(seed, int(np.prod(shape)))
    u = (x + np.float32(0.5)) * np.float32(2**-32)
    angle = (y + np.float32(0.5)) * np.float32(2 * np.pi * 2**-32)
    noise = np.sqrt(-2 * np.log(u)) * np.sin(angle)
    return torch.from_numpy(noise).to(dtype or torch.float16).reshape(shape)


def normal_pair(a, b, *, fused_angle=False):
    u = (a.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    word = b.astype(np.float32)
    if fused_angle:
        # Round only after the multiply-add, as in the LTX ancestral sampler.
        angle = ((word.astype(np.float64) + 0.5) * float(turn)).astype(np.float32)
    else:
        angle = (word + np.float32(0.5)) * turn
    radius = np.sqrt(-2 * np.log(u))
    return radius * np.sin(angle), radius * np.cos(angle)


def normal_double(seed, shape, counter):
    a, b, c, d = philox_words(seed, np.arange(np.prod(shape)), counter)
    left = a ^ (b << 21)
    right = c ^ (d << 21)
    radius = np.sqrt(-2 * np.log((left.astype(np.float64) + 0.5) * 2**-53))
    angle = (right.astype(np.float64) + 0.5) * (2**-52 * np.pi)
    return (radius * np.sin(angle)).reshape(shape)


def _normal_block(seed, shape, counter, pair):
    # A100 launches at most 108 SMs with 2048 threads per SM.
    size = int(np.prod(shape))
    threads = min(256 * ((size + 255) // 256), 108 * 2048)
    if size > 4 * threads:
        raise ValueError(f"Shape {shape} requires more than one Philox block")
    x, y, z, w = _philox(seed, threads, counter)

    values = pair(x, y)
    if size > 2 * threads:
        values += pair(z, w)
    return np.concatenate(values)[:size].reshape(shape)


def normal_block(seed, shape, counter, *, fused_angle=False):
    pair = partial(normal_pair, fused_angle=fused_angle)
    return _normal_block(seed, shape, counter, pair)


def _draw_blocks(seed, shape, counter, pair):
    size = math.prod(shape)
    block = 4 * 108 * 2048
    if size <= block:
        return _normal_block(seed, shape, counter, pair)
    values = np.empty(size, dtype=np.float32)
    for index, start in enumerate(range(0, size, block), start=counter):
        part = values[start : start + block]
        part[:] = _normal_block(seed, part.shape, index, pair)
    return values.reshape(shape)


def sfu_numpy_noise(seed, shape, *, numpy_sine=False):
    """Use the A100 radius with NumPy cosine and the requested sine."""
    import torch
    from _imm_normal import normal, radius

    def pair(x, y):
        turn = np.float32(2 * np.pi * 2**-32)
        angle = ((y.astype(np.float32).astype(np.float64) + 0.5) * float(turn)).astype(
            np.float32
        )
        r = radius(x)
        sine = r * np.sin(angle) if numpy_sine else normal(x, y)
        return sine, r * np.cos(angle)

    return torch.from_numpy(_draw_blocks(seed, shape, 0, pair))


def sfu_pair(x, y, *, host_cosine=False):
    from _imm_normal import normal, normal_cos

    if host_cosine:
        from _imm_normal import normal_cos_f64 as normal_cos

    x, y = x.astype(np.float32), y.astype(np.float32)
    return normal(x, y), normal_cos(x, y)


def sfu_noise(shape, *, generator, device, dtype, counter=0, host_cosine=False):
    """Match the A100 sine and cosine rounding before the output cast."""
    import torch

    pair = partial(sfu_pair, host_cosine=host_cosine)
    values = _draw_blocks(generator.initial_seed(), shape, counter, pair)
    return torch.from_numpy(values).to(dtype).to(device)


def klein_latents(seed, *, width=1024, height=1024):
    import torch

    shape = (1, 128, height // 16, width // 16)
    return torch.from_numpy(normal_block(seed, shape, 0)).bfloat16()


def draw_noise(
    shape, *, generator, device, dtype, counter=0, fused_angle=False, pair=None
):
    """Draw a latent from a Philox block offset, up to four values per A100 thread."""
    import torch

    if pair is None:
        pair = partial(normal_pair, fused_angle=fused_angle)
    values = _draw_blocks(generator.initial_seed(), shape, counter, pair)
    return torch.from_numpy(values).to(dtype).to(device)


class PhiloxNoise:
    """Advance the A100 Philox offset across successive denoising steps."""

    def __init__(self, seed, *, counter=0, fused_angle=False, pair=None):
        import torch

        self.generator = torch.Generator().manual_seed(seed)
        self.counter = counter
        self.fused_angle = fused_angle
        self.pair = pair

    def __call__(self, shape, *, device, dtype):
        values = draw_noise(
            shape,
            generator=self.generator,
            device=device,
            dtype=dtype,
            counter=self.counter,
            fused_angle=self.fused_angle,
            pair=self.pair,
        )
        self.counter += math.ceil(math.prod(shape) / (4 * 108 * 2048))
        return values

    def like(self, x):
        return self(x.shape, device=x.device, dtype=x.dtype)


def sampler_noise(x, seed=None):
    import torch

    counter = 0

    def draw(sigma, sigma_next):
        nonlocal counter
        values = normal_block(seed, x.shape, counter)
        counter += 1
        return torch.from_numpy(values).to(x)

    return draw
