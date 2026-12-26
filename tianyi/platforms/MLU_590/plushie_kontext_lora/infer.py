"""Turn a source image into a plush toy with Kontext on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit
from tianyi.platforms.MLU_590.kontext_dev import load_then_offload

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/plushie_kontext_lora/config.json"
    )
    run_cli(
        load_then_offload,
        partial(edit, prepare_image=None, generator_device="cpu"),
        config,
        __doc__,
    )
