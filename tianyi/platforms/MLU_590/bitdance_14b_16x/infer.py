"""Generate images with BitDance-14B-16x on an MLU590."""

from pathlib import Path

from modeling.t2i_pipeline import BitDanceT2IPipeline

from tianyi.models.bitdance import run
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/bitdance_14b_16x/config.json"


def load_pipeline(weights):
    set_precision()
    return BitDanceT2IPipeline(model_path=weights, device="mlu:0")


if __name__ == "__main__":
    run(CONFIG, __doc__, load_pipeline)
