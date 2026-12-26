"""Generate images with Vintedois Diffusion v0.2 on MetaX C500."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.models.vintedois_diffusion_v0_2 import infer

if __name__ == "__main__":
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
