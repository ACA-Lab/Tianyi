"""Generate a Canny-guided image with SD3.5 Large on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd35_large_canny import infer as reference

if __name__ == "__main__":
    run_cli(
        reference.load_model,
        reference.generate,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
