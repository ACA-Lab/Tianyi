"""Generate images with FLUX Handwriting on MetaX C500."""

from pathlib import Path

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.fofr_flux_handwriting import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
