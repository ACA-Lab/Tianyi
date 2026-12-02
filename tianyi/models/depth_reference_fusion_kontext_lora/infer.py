"""Edit a source image with Depth Reference Fusion Kontext LoRA."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_then_offload


def load_pipeline(config):
    pipe, prefix = load_then_offload(config)
    pipe.vae.enable_tiling()
    return pipe, prefix


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, prepare_image=None),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
