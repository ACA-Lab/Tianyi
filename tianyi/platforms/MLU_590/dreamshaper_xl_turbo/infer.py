"""Generate images with DreamShaper XL Turbo on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/dreamshaper_xl_turbo/config.json"


def main():
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from tianyi.models.dreamshaper_xl_turbo.infer import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(partial(load_pipeline, device="mlu:0"), CONFIG, __doc__)


if __name__ == "__main__":
    main()
