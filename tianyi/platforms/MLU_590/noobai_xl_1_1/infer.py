"""Generate images with NoobAI XL 1.1 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/noobai_xl_1_1/config.json"


def load_mlu_pipeline(config):
    for module in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion_xl import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
