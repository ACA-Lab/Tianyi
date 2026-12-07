"""Edit images with Stable Diffusion XL Base 1.0 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.diffusers_img2img import edit_resized
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_base_1_img2img import infer
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(edit_resized, size=(1024, 1024), generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
