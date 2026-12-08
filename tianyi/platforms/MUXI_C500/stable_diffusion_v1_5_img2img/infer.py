"""Edit images with the original Stable Diffusion v1.5 checkpoint on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.stable_diffusion_v1_5_img2img import infer as reference

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        reference.edit,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
