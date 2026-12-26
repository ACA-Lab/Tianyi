"""Replay FastGAN's qualified initial and per-layer noise draws on MLU590."""

import torch

from tianyi.models.fastgan import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

NOISE_SIDES = (8, 8, 32, 32, 128, 128, 512, 512)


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
