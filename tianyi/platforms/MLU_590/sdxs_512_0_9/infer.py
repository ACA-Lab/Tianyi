"""Generate an image in one step with SDXS 512 v0.9 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained
from tianyi.platforms.MLU_590.sd_philox import generate

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxs_512_0_9/config.json"


if __name__ == "__main__":
    run_cli(
        load_pretrained,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
