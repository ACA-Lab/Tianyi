"""Run the resident BF16 Z-Image-Turbo pipeline on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_checkpoint import load_pipeline
from tianyi.models.z_image_turbo import infer

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, cpu_offload=False),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
