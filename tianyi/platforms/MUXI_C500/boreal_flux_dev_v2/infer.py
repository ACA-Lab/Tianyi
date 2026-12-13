"""Generate images with Boreal FLUX Dev v2 on MetaX C500."""

from pathlib import Path

from tianyi.models.boreal_flux_dev_v2 import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
