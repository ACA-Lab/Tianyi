"""Generate an image from a SAM region map on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sam_segmentation_controlnet import infer

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
