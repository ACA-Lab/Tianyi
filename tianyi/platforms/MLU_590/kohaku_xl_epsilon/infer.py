"""Generate anime illustrations with Kohaku XL Epsilon on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.kohaku_xl_epsilon.precision import apply_precision
from tianyi.platforms.MLU_590.sdxl_precision import load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/kohaku_xl_epsilon/config.json"


def load_kohaku(config):
    pipe = load_pipeline(config)
    apply_precision(pipe)
    return pipe


if __name__ == "__main__":
    run_cli(load_kohaku, CONFIG, __doc__)
