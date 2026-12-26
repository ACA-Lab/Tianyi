"""Generate images from SAM segmentation maps on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["transformer_engine"] = None
    from tianyi.models.sam_segmentation_controlnet.infer import generate, load_pipeline

    set_precision()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(generate, device="mlu:0"),
        models / "sam_segmentation_controlnet/config.json",
        __doc__,
    )


if __name__ == "__main__":
    main()
