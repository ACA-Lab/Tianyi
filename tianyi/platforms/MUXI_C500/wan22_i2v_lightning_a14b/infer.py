"""Animate a reference image with Wan2.2 I2V A14B Lightning on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan22_i2v_lightning_a14b import infer


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # Diffusers keeps time embeddings and normalization layers in FP32.
    pipe.transformer.to(dtype=torch.bfloat16)
    pipe.transformer_2.to(dtype=torch.bfloat16)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        image_conditioned=True,
        save_video=write_rounded_video,
    )
