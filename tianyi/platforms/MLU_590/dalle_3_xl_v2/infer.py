"""Run the DALL-E 3 XL v2 LoRA on Fluently XL v2 with MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sd_philox import generate


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.dalle_3_xl_v2.infer import load_pipeline as load_sdxl

    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/dalle_3_xl_v2"
    run_cli(
        load_pipeline,
        model / "config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
