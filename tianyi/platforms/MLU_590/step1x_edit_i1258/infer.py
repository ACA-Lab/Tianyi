"""Edit an image with the native Step1X-Edit i1258 generator on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/step1x_edit_i1258/config.json"


def main():
    sys.modules["deepspeed"] = None
    from tianyi.models.step1x_edit_i1258.infer import edit, load_pipeline

    set_precision()
    run_cli(partial(load_pipeline, device="mlu:0"), edit, CONFIG, __doc__)


if __name__ == "__main__":
    main()
