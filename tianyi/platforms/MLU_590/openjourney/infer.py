"""Generate images with Openjourney on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import generate_from_noise, load_pretrained

CONFIG = Path(__file__).resolve().parents[3] / "models/openjourney/config.json"


def load_pipeline(config):
    import torch

    return load_pretrained(config).to(dtype=torch.float16)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate_from_noise,
        sampling_overrides={"generator_device": "mlu:0"},
    )
