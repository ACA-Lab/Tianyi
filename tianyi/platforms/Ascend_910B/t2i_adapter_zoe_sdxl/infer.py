"""Generate an image from a depth map with the SDXL ZoeDepth adapter."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.t2i_adapter_zoe_sdxl.infer import generate, load_adapter
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu
from tianyi.platforms.Ascend_910B.sdxl_controlnet import generate as generate_sdxl


def load_pipeline(config):
    pipe = load_adapter(config, device="npu:0")
    use_exact_geglu(pipe.unet)
    return pipe


if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/t2i_adapter_zoe_sdxl/config.json"
    )
    run_cli(
        load_pipeline, partial(generate_sdxl, generate_image=generate), config, __doc__
    )
