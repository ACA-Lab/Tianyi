"""Generate a luminance-conditioned image with ControlNet on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.viscose_brightness_controlnet import infer as reference

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        reference.generate,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
