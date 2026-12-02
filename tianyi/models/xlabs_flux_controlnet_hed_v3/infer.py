"""Generate an image with XLabs FLUX ControlNet HED v3."""

from functools import partial
from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.image_to_image import run_cli
from tianyi.models.xlabs_controlnet.model import generate, load_pipeline


def hed_annotator(config):
    from src.flux.util import Annotator

    return Annotator(
        "hed", device="cuda", hed_checkpoint=hf_hub_download(**config["hed_detector"])
    )


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, annotator=hed_annotator),
        generate,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
