"""Generate images with Kandinsky 2.2 Composite on MLU590."""

from pathlib import Path

from tianyi.models.kandinsky_2_2 import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/kandinsky_2_2_composite/config.json"
)


def load_mlu_pipeline(config):
    set_precision()
    return load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
