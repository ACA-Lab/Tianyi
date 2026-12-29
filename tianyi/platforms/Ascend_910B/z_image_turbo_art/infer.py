"""Generate images with Z-Image-Turbo-Art on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_turbo_art import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.z_image import generate

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    run_cli(
        partial(infer.load_pipeline, device="npu:0", threads=4),
        config,
        __doc__,
        generate=generate,
    )
