"""Animate a still image with Stable Video Diffusion on one Ascend 910B."""

from pathlib import Path

from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def run(infer, *, prepare_condition=None):
    use_fp32()
    # Image augmentation and latent sampling advance the same CPU generator.
    with cpu_generator():
        infer.run_cli(
            infer.load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            image_only=True,
            prepare_condition=prepare_condition,
            device="npu:0",
            placement_override="resident",
        )
