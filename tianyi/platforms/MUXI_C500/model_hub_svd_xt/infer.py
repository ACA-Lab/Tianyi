"""Animate a still image with Model Hub SVD-XT on MetaX C500."""

from pathlib import Path

from tianyi.models.model_hub_svd_xt import infer
from tianyi.models.stable_video_diffusion import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline, Path(infer.__file__).with_name("config.json"), image_only=True
    )
