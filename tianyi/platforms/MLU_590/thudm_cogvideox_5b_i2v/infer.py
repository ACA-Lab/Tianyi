"""Generate video with THUDM CogVideoX-5B I2V on MLU590."""

from pathlib import Path

import torch

from tianyi.models.thudm_cogvideox_5b_i2v.infer import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(4)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/thudm_cogvideox_5b_i2v/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        image_conditioned=True,
        placement_override="resident",
        resident_device="mlu:0",
        generator_device="mlu:0",
    )
