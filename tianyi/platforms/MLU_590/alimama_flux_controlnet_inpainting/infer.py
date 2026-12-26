"""Run Alimama FLUX ControlNet Inpainting on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    from tianyi.models.alimama_flux_controlnet_inpainting import infer

    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(infer.edit, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
