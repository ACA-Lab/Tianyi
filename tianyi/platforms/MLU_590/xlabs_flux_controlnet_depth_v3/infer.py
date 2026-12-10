"""Generate images with native XLabs FLUX ControlNet Depth v3 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/xlabs_flux_controlnet_depth_v3/config.json"
)


def load_pipeline(config):
    from tianyi.models.xlabs_controlnet.model import load_pipeline as load_controlnet
    from tianyi.models.xlabs_flux_controlnet_depth_v3.infer import depth_annotator

    set_precision()
    return load_controlnet(
        config, annotator=partial(depth_annotator, device="cpu"), device="mlu:0"
    )


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.xlabs_controlnet.model import generate

    run_cli(load_pipeline, generate, CONFIG, __doc__)
