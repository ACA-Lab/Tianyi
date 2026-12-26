import torch

from tianyi.models.aura_flow_pipeline import load_components
from tianyi.platforms.Ascend_910B.noise import normal_noise
from tianyi.platforms.Ascend_910B.stable_diffusion import main as generate


def load_pipeline(config, *, device):
    return load_components(config).to(device)


def latents(seed, height, width):
    values = normal_noise(seed, 4 * (height // 8) * (width // 8))
    return torch.from_numpy(values).reshape(1, 4, height // 8, width // 8).half()


def main(name):
    generate(name, load_pipeline, draw=latents)
