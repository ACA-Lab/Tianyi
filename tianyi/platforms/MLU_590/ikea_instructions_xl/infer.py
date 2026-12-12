"""Generate images with IKEA Instructions XL on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/ikea_instructions_xl/config.json"


def main():
    for module in ("deepspeed", "xformers", "transformer_engine", "mistral_common"):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion_xl import load_lora_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(partial(load_lora_pipeline, device="mlu:0"), CONFIG, __doc__)


if __name__ == "__main__":
    main()
