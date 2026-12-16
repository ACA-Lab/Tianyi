"""Edit images with the Diffusers Stable Diffusion 1.5 pipeline on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_diffusers_img2img import infer

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
