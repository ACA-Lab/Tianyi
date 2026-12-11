"""Generate images with El Zipang on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.el_zipang.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/el_zipang/config.json"


if __name__ == "__main__":
    set_precision()
    run_cli(partial(load_pipeline, device="mlu:0"), CONFIG, __doc__)
