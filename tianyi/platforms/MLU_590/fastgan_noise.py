"""Replay FastGAN's qualified initial and per-layer noise draws on MLU590."""

import numpy as np
import torch

from tianyi.models.fastgan import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

NOISE_SIDES = (8, 8, 32, 32, 128, 128, 512, 512)


def normal_noise(seed, counter, count):
    # These draws use only the first pair of each CUDA Philox thread.
    threads = min(((count + 255) // 256) * 256, 108 * 2048)
    x = np.full(threads, counter, dtype=np.uint64)
    y = w = np.zeros(threads, dtype=np.uint64)
    z = np.arange(threads, dtype=np.uint64)
    mask = (1 << 32) - 1
    key_x, key_y = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key_x, right & mask
        z, w = (left >> 32) ^ w ^ key_y, left & mask
        key_x = (key_x + 0x9E3779B9) & mask
        key_y = (key_y + 0xBB67AE85) & mask

    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    noise = radius * np.sin(angle)
    if count > threads:
        noise = np.concatenate((noise, radius * np.cos(angle)))
    return noise[:count]


def sample_image(model, seed, device):
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    native_randn = torch.randn
    native_randn(1, 256, 1, 1, device=device, dtype=torch.float32)
    latent = torch.from_numpy(normal_noise(seed, 0, 256)).reshape(1, 256, 1, 1)
    draws = 0

    def layer_noise(*args, **kwargs):
        nonlocal draws
        native = native_randn(*args, **kwargs)
        if draws == len(NOISE_SIDES):
            raise ValueError("Unexpected extra FastGAN noise draw")
        side = NOISE_SIDES[draws]
        if native.shape != (1, 1, side, side) or native.dtype != torch.float32:
            raise ValueError("Unexpected FastGAN layer noise shape or dtype")
        draws += 1
        array = normal_noise(seed, draws, side * side).reshape(native.shape)
        return torch.from_numpy(array).to(native.device)

    torch.randn = layer_noise
    try:
        image, _ = model(latent.to(device))
    finally:
        torch.randn = native_randn
    if draws != len(NOISE_SIDES):
        raise ValueError("FastGAN did not draw noise for all eight layers")
    return image


def run(config):
    set_precision()
    run_cli(config, device="mlu:0", sample=sample_image)
