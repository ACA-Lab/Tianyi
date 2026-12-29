"""Refine an image with SDXL 1.0 on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_refiner_1_img2img import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with cpu_generator():
        run_cli(
            partial(infer.load_pipeline, device="npu:0"), infer.edit, config, __doc__
        )
