"""Extend an image to the right with Krea 2 Turbo and the Outpaint adapter."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.krea2_outpaint.infer import edit
from tianyi.platforms.MLU_590.krea2_turbo import download_turbo
from tianyi.platforms.MLU_590.precision import set_precision

HERE = Path(__file__).resolve()
CONFIG = HERE.parents[3] / "models/krea2_outpaint/config.json"


def load_pipeline(config):
    from tianyi.models.krea2_edit import load_pipeline as load

    set_precision()
    return load(config, base=download_turbo(), device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)
