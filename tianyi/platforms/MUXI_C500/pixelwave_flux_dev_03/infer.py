"""Generate images with PixelWave FLUX.1-dev 03 on MetaX C500."""

from pathlib import Path

from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/pixelwave_flux_dev_03/config.json"
)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
