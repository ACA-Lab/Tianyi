"""Condition SD 1.5 on a MediaPipe face mesh on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.controlnet_mediapipe_face.infer import generate, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.controlnet import sample
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    run_cli(
        partial(load_pipeline, device="npu:0"),
        partial(generate, sample=sample),
        Path(__file__).resolve().parents[3]
        / "models/controlnet_mediapipe_face/config.json",
        __doc__,
    )
