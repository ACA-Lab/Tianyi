"""Generate images with FLUX Monochrome Manga on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/flux_monochrome_manga/config.json"
)


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from tianyi.models.flux_checkpoint import load_pipeline as load_checkpoint
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_checkpoint(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
