"""Generate images with Z-Image-Turbo on Ascend 910B."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_checkpoint import load_checkpoint
from tianyi.models.z_image_turbo import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.z_image import generate


def load_pipeline(config):
    return load_checkpoint(config).to("npu:0")


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    run_cli(load_pipeline, config, __doc__, generate=generate)
