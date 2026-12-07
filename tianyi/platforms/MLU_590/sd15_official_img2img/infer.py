"""Edit images with the published Diffusers SD 1.5 pipeline on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_img2img import edit, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit, generator_device="mlu:0"),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
