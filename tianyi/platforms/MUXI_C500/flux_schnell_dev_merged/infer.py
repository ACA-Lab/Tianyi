"""Generate images with FLUX.1 Schnell–Dev on one MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.flux_schnell_dev_merged.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/flux_schnell_dev_merged/config.json"
)

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, text_encoder_device="cuda:0"),
        CONFIG,
        __doc__,
    )
