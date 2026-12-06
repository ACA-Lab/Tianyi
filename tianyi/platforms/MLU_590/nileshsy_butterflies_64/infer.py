"""Generate 64 × 64 butterfly images with DDPM on MLU590."""

from pathlib import Path

import torch

from tianyi.platforms.MLU_590.ddpm import run

if __name__ == "__main__":
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/nileshsy_butterflies_64/config.json"
    )
    run(config)
