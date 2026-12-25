"""Reconstruct contiguous FP32 A100 Philox draws on the host."""

import ctypes
import hashlib
import math
import os
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_words

# Hash the decoded deltas so different zlib versions can share a cache.
DIGESTS = {
    "sin": "ca52285581f0b398c3df70aec6add1aa03f179568d878891ceef552be3628598",
    "cos": "3bece31ce714ff559ba3fe3cd8da19b33fa0d6f8c95e0f717ff7edce10a3e3de",
}
EXPONENTS = range(-32, 3)


def cache_directory():
    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    return home / "tianyi/a100-sincos"


@lru_cache(maxsize=2)
def load_table(name):
    path = cache_directory() / f"{name}.raw"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python3 -m scripts.build_mlu590_sincos on an A100 first."
        )
    data = path.read_bytes()
    checksum = hashlib.sha256()
    rows = []
    for exponent in EXPONENTS:
        decoder = zlib.decompressobj()
        block = decoder.decompress(data)
        data = decoder.unused_data
        checksum.update(block)
        # Each run starts at a new FP32 mantissa. Restore the exponent for lookup.
        deltas = np.frombuffer(block, "<i4").reshape(2, -1)
        positions, values = deltas.cumsum(axis=1, dtype=np.int32)
        positions += (exponent + 127) << 23
        rows.append((positions, values.view(np.float32)))
    if data or checksum.hexdigest() != DIGESTS[name]:
        raise ValueError(f"Invalid A100 trigonometric table at {path}")
    return tuple(np.concatenate(parts) for parts in zip(*rows))


@lru_cache(maxsize=1)
def sine_table():
    # Expand once for samplers that make billions of lookups per evaluation.
    positions, values = load_table("sin")
    return np.repeat(values, np.diff(positions, append=(127 + 3) << 23))


def load_draw(name):
    draw = getattr(ctypes.CDLL("/opt/tianyi/ursa/nova_noise.so"), name)
    draw.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    return draw


def trig(name, angles):
    positions, values = load_table(name)
    indices = np.searchsorted(positions, angles.view(np.int32), side="right")
    return values[indices - 1]


def multiply_add(a, b, c):
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + c).astype(
        np.float32
    )


def cuda_log(uniform):
    # Match the FP32 logarithm used in the CUDA 12.4 Box-Muller transform.
    bits = uniform.view(np.int32)
    exponent = (bits - 1059760811) & -8388608
    power = (exponent >> 23).astype(np.float32)
    x = (bits - exponent).view(np.float32) - np.float32(1)
    coefficients = np.array(
        [
            0xBE055027,
            0x3E1039F6,
            0xBDF8CDCC,
            0x3E0F2955,
            0xBE2AD8B9,
            0x3E4CED0B,
            0xBE7FFF22,
            0x3EAAAA78,
            0xBF000000,
        ],
        dtype=np.uint32,
    ).view(np.float32)
    p = coefficients[0]
    for coefficient in coefficients[1:]:
        p = multiply_add(p, x, coefficient)
    return multiply_add(power, np.float32(np.log(2)), multiply_add(p * x, x, x))


def radius(uniform):
    return np.sqrt(-2 * cuda_log(uniform))


def normal_noise(seed, count, offset=0, *, positive_radius=False):
    """Return a flat draw and the next cuRAND offset for this generator."""
    if offset % 4 or offset < 0 or count <= 0:
        raise ValueError(
            "Expected a positive count and a nonnegative offset divisible by four"
        )
    threads = min((count + 255) // 256 * 256, 108 * 2048)
    noise = np.empty(count, dtype=np.float32)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    start = 0
    while start < count:
        x, y, z, w = philox_words(seed, offset // 4, threads)
        offset += 4
        for a, b in ((x, y), (z, w)):
            r = radius(a.astype(np.float32) * scale + scale * 0.5)
            if positive_radius:
                # At u=1, Ideogram starts with +0 before applying the angle.
                np.abs(r, out=r)
            angles = multiply_add(b.astype(np.float32), turn, turn * 0.5)
            for name in ("sin", "cos"):
                end = min(start + threads, count)
                noise[start:end] = r[: end - start] * trig(name, angles[: end - start])
                if end == count:
                    return noise, offset
                start = end


def draw_fp16_latents(shape, *, generator, device, dtype):
    """Advance the generator once per FP16 draw, including multi-frame draws."""
    import torch

    if dtype != torch.float16:
        raise ValueError("Expected FP16 latents")
    noise, offset = normal_noise(
        generator.initial_seed(), math.prod(shape), generator.get_offset()
    )
    generator.set_offset(offset)
    return torch.from_numpy(noise.astype("float16")).reshape(shape).to(device)


def initial_noise(shape, *, generator, device, dtype, positive_zero=False):
    import torch
    from diffusers.utils.torch_utils import randn_tensor

    # Advance the MLU generator once before replacing the draw with A100 noise.
    native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    noise, _ = normal_noise(generator.initial_seed(), native.numel())
    if positive_zero:
        # CUDA adds the zero mean before rounding to BF16.
        noise += 0.0
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def draw_edit_noise(shape, *, generator, device, dtype, layout=None):
    """Follow the A100 generator through VAE encoding and denoising."""
    import torch

    noise, offset = normal_noise(
        generator.initial_seed(), math.prod(shape), generator.get_offset()
    )
    generator.set_offset(offset)
    # CUDA adds the mean before rounding to the requested dtype, even for -0.
    noise += 0.0
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)
