"""Inpaint the background with Kolors on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kolors_inpainting import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        run_cli(
            partial(infer.load_pipeline, device="npu:0"),
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
