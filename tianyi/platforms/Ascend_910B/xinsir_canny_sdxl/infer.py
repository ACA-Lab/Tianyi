"""Generate from a Canny map with Xinsir ControlNet and SDXL."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_controlnet import load_dpm_pipeline
from tianyi.models.xinsir_canny_sdxl import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl_controlnet import generate

if __name__ == "__main__":
    use_fp32()
    run_cli(
        partial(load_dpm_pipeline, device="npu:0"),
        generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
