"""Generate images with Illustrious XL v0.1 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_base_lora import apply_fp16_unet


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
    from tianyi.platforms.MLU_590.sd_fp16 import separate_linear_bias

    pipe = load_sdxl(config, device="mlu:0", upcast_vae=True)
    separate_linear_bias(pipe.unet)
    return apply_fp16_unet(pipe, native_norm=True)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
