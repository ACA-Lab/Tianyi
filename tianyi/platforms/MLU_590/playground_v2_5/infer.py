"""Run Playground v2.5 on one MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/playground_v2_5/config.json"


def load_pipeline(config):
    prepare_runtime()

    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline, CONFIG, __doc__, sampling_overrides={"generator_device": "mlu"}
    )
