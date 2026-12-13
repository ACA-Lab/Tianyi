"""Generate pixel art with the FLUX.2 Klein 4B LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.klein_pixel_art import infer

    set_precision()
    config = Path(infer.__file__).with_name("config.json")
    run_cli(partial(infer.load_pipeline, device="mlu:0"), config, __doc__)


if __name__ == "__main__":
    main()
