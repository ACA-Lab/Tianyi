"""Run the Proteus v0.3 Diffusers example on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/proteus_v0_3_author/config.json"


def load_pipeline(config):
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.proteus_v0_2.infer import load_pipeline as load_sdxl

    set_precision()
    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
