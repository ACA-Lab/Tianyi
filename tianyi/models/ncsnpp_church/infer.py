from pathlib import Path

import numpy as np
import torch
from diffusers import ScoreSdeVePipeline, ScoreSdeVeScheduler

from tianyi.models.unconditional_ddpm import run_cli


def validate_image(image):
    pixels = np.asarray(image)
    if pixels.shape != (256, 256, 3) or pixels.std() <= 1:
        raise ValueError("Expected a nonconstant 256×256 RGB church sample")


@torch.inference_mode()
def main(device="cuda"):
    run_cli(
        Path(__file__).with_name("config.json"),
        device=device,
        pipeline_class=ScoreSdeVePipeline,
        scheduler_class=ScoreSdeVeScheduler,
        validate_image=validate_image,
    )


if __name__ == "__main__":
    main()
