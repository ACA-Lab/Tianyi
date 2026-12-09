"""Edit an image with Kolors Img2Img on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.kolors_img2img import infer

    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(infer.edit, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
