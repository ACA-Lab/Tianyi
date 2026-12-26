"""Reproduce the A100 latent and layer noise for the HugGAN FastGAN generator."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
from huggan_fastgan.layers import Noise

from tianyi.models.fastgan import load_generator, run_cli, save_image
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_pair


class NoiseStream:
    def __init__(self, seed):
        self.seed = seed
        self.counter = 0

    def draw(self, shape, device):
        count = int(np.prod(shape))
        # A100 dispatches 256-thread blocks across 108 SMs.
        threads = min((count + 255) // 256 * 256, 108 * 2048)
        if count > 2 * threads:
            raise ValueError(f"Unsupported FastGAN noise shape {shape}")
        x, y = philox_pair(self.seed, threads, self.counter)
        self.counter += 1
        uniform = (x + 0.5) * np.float32(2**-32)
        angle = (y + 0.5) * np.float32(2 * np.pi * 2**-32)
        radius = np.sqrt(-2 * np.log(uniform))
        values = radius * np.sin(angle)
        if count > threads:
            values = np.concatenate((values, radius * np.cos(angle)))
        return torch.from_numpy(values[:count].reshape(shape)).to(device)

    def inject(self, layer, image):
        batch, _, height, width = image.shape
        noise = self.draw((batch, 1, height, width), image.device)
        return layer._weight * noise + image


@torch.inference_mode()
def generate(config, output, count, seed):
    use_fp32()
    model = load_generator(config)
    layers = []
    for layer in model.modules():
        if hasattr(layer, "weight_orig"):
            torch.nn.utils.remove_spectral_norm(layer)
        if isinstance(layer, Noise):
            layers.append(layer)
    model.to("npu:0")
    output.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        torch.manual_seed(seed + index)
        stream = NoiseStream(seed + index)
        for layer in layers:
            layer.forward = partial(stream.inject, layer)
        latent = stream.draw((1, 256, 1, 1), "npu:0")
        image, _ = model(latent)
        save_image(image, output / f"{index:04d}.png")


def main(name):
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(config, generate)
