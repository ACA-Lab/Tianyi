"""Generate images with the FLUX Paul Cézanne LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.openfree_flux_paul_cezanne import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
