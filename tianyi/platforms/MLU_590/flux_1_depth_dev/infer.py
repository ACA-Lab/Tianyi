"""Generate an image from a depth map and caption on MLU590."""

from pathlib import Path

from tianyi.models import flux_control
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/flux_1_depth_dev/config.json"


def load_pipeline(config):
    set_precision()
    return flux_control.load_pipeline(config, offload_device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, flux_control.generate, CONFIG, __doc__)
