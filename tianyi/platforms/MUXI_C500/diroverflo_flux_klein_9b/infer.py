"""Generate an image with the Diroverflo LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.diroverflo_flux_klein_9b import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
