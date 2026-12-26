"""Apply the Miyazaki CartoonGAN style to a photo."""

from functools import partial
from pathlib import Path

from tianyi.models.cartoongan.model import edit, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/anime_background_gan_miyazaki/config.json"
    )
    run_cli(
        partial(load_pipeline, device="npu:0"),
        edit,
        config,
        __doc__,
        prompt_required=False,
    )
