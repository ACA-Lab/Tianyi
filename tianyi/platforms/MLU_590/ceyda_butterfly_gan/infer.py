"""Generate 512 × 512 butterfly images with LightweightGAN on MLU590."""

import numpy as np
import torch

from tianyi.models.ceyda_butterfly_gan.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def initial_noise(seed, dimension, device):
    # The archived 256-element CUDA draw uses the first value of each Philox thread.
    mask = (1 << 32) - 1
    x = y = w = np.zeros(dimension, dtype=np.uint64)
    z = np.arange(dimension, dtype=np.uint64)
    key_x, key_y = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key_x, right & mask
        z, w = (left >> 32) ^ w ^ key_y, left & mask
        key_x = (key_x + 0x9E3779B9) & mask
        key_y = (key_y + 0xBB67AE85) & mask

    scale = np.float32(2**-32)
    angle_scale = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(np.float64) * angle_scale + angle_scale / 2).astype(np.float32)
    noise = np.sqrt(np.float32(-2) * np.log(uniform)) * np.sin(angle)
    return torch.from_numpy(noise.reshape(1, dimension)).to(device)


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", sample_noise=initial_noise)
