"""Generate images with the Cute 3D Kawaii FLUX LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.strangerzone_flux_cute_3d_kawaii import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
