"""Map CUDA tensor indices to Philox subsequences."""

import numpy as np


def philox_counters(seed, offset, count):
    mask = (1 << 32) - 1
    block = offset // 4
    x = np.full(count, block & mask, dtype=np.uint64)
    y = np.full(count, block >> 32, dtype=np.uint64)
    z = np.arange(count, dtype=np.uint64)
    w = np.zeros(count, dtype=np.uint64)
    key0, key1 = seed & mask, seed >> 32
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key0, right & mask
        z, w = (left >> 32) ^ w ^ key1, left & mask
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask
    return x, y, z, w


def philox_words(seed, offset, count):
    return philox_counters(seed, offset, count)[:2]


def float32_normal(seed, offset, shape, *, fused_rounding=False):
    x, y = philox_words(seed, offset, int(np.prod(shape)))
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    source_dtype = np.float64 if fused_rounding else np.float32
    uniform = (x.astype(source_dtype) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(source_dtype) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return (radius * np.sin(angle)).reshape(shape)


def fp16_normal(seed, offset, shape, *, fused_rounding=False):
    return float32_normal(seed, offset, shape, fused_rounding=fused_rounding).astype(
        np.float16
    )


def _normal_pair(first, second, fused_rounding):
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    source_dtype = np.float64 if fused_rounding else np.float32
    uniform = (first.astype(source_dtype) * scale + scale / 2).astype(np.float32)
    angle = (second.astype(source_dtype) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return radius * np.sin(angle), radius * np.cos(angle)


def a100_fp16_normal4(seed, offset, shape, *, fused_rounding=True):
    """Reproduce the A100 normal4 layout for a full 108-SM grid."""
    count = int(np.prod(shape))
    noise = np.empty(count, dtype=np.float32)
    threads = 108 * 2048
    size = threads * 4
    for start in range(0, count, size):
        x, y, z, w = philox_counters(seed, offset + start // size * 4, threads)
        tile = np.concatenate(
            (*_normal_pair(x, y, fused_rounding), *_normal_pair(z, w, fused_rounding))
        )
        noise[start : start + size] = tile[: count - start]
    return noise.reshape(shape).astype(np.float16)


def flux_randn_tensor(shape, generator, device, dtype):
    import torch

    # The CUDA sampler advances one Philox block for the initial latents.
    offset = generator.get_offset()
    noise = float32_normal(generator.initial_seed(), offset, shape)
    generator.set_offset(offset + 4)
    return torch.from_numpy(noise).to(dtype=dtype).to(device=device)


def prepare_pndm_latents(
    prepare,
    batch_size,
    num_channels_latents,
    height,
    width,
    dtype,
    device,
    generator,
    latents=None,
):
    import torch

    native = prepare(
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents,
    )
    if latents is not None:
        return native
    # Keep the generator advance and use A100's first draw for PNDM.
    noise = fp16_normal(generator.initial_seed(), 0, native.shape)
    return torch.from_numpy(noise).to(device=device)
