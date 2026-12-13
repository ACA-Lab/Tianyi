"""Run the four-step SDXL-Lightning UNet on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/sdxl_lightning_4step_unet/config.json"
)


def load_pipeline(config):
    from tianyi.models.sdxl_lightning_4step_unet.infer import load_pipeline as load_sdxl

    return load_sdxl(config, device="cpu").to("mlu:0")


def main():
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    set_precision()
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
