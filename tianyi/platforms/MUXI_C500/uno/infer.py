"""Generate an image from a reference photo and a prompt with UNO on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.uno import infer

if __name__ == "__main__":
    config = Path(infer.__file__).with_name("config.json")
    run_cli(infer.load_pipeline, infer.generate, config, __doc__)
