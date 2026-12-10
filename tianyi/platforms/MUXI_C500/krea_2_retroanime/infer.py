"""Generate images with Krea 2 Retroanime on MetaX C500."""

from pathlib import Path

from tianyi.models.krea_2_retroanime import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
