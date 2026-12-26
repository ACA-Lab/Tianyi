"""Edit an image with EimisAnimeDiffusion 1.0v on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models" / "eimis_anime_diffusion_img2img"

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.sd15_img2img import edit, load_pipeline

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit, generator_device="mlu:0"),
        MODEL / "config.json",
        __doc__,
    )
