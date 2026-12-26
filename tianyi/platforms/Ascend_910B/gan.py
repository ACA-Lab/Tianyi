from pathlib import Path

import torch

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def latent(seed, width):
    return torch.from_numpy(normal_block(seed, (1, width), 0)).to("npu:0")


def freeze_spectral_norm(model):
    # In evaluation mode the spectral norm uses fixed singular vectors.
    for layer in model.modules():
        if hasattr(layer, "weight_orig"):
            torch.nn.utils.remove_spectral_norm(layer)


def generate(name, run, *, freeze_weights=False):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    if freeze_weights:
        run(config, device="npu:0", draw=latent, prepare=freeze_spectral_norm)
    else:
        run(config, device="npu:0", draw=latent)
