"""Generate an image with XLabs FLUX ControlNet Depth v3."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.midas_depth import MidasDepth
from tianyi.models.xlabs_controlnet.model import generate, load_pipeline


def depth_annotator(config, *, device="cuda:0"):
    estimate = MidasDepth(config["depth_estimator"], device=device)

    def annotate(image, width, height):
        return estimate(image).resize((width, height))

    return annotate


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, annotator=depth_annotator),
        generate,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
