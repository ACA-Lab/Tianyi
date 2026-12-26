"""Generate an image with Ovis-Image-7B on MetaX C500."""

from pathlib import Path

from tianyi.models.ovis_image_7b import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
