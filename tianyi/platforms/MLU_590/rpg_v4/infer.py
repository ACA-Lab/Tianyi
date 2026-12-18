"""Generate images with RPG v4 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw

CONFIG = Path(__file__).resolve().parents[3] / "models/rpg_v4/config.json"


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.rpg_v4.infer import load_pipeline as load_rpg

    return load_rpg(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate_from_first_draw,
        sampling_overrides={"generator_device": "mlu:0"},
    )
