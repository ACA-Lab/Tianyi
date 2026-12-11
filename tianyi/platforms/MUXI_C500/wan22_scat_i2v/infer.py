"""Animate a reference image with Wan 2.2 Scat I2V on MetaX C500."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan22_scat_i2v import infer as reference

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        image_conditioned=True,
    )
