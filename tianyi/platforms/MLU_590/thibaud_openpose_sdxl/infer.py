"""Generate images from pose maps with SDXL OpenPose ControlNet on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.thibaud_openpose_sdxl.infer import generate, load_controlnet
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/thibaud_openpose_sdxl/config.json"
)


def load(config):
    set_precision()
    return load_controlnet(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load, generate, CONFIG, __doc__)
