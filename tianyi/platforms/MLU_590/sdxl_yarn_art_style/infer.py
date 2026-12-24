"""Generate images with SDXL Yarn Art Style on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590 import sdxl_base_lora


def load_pipeline(config):
    pipe = sdxl_base_lora.load_pipeline(config)
    from tianyi.platforms.MLU_590.sd_fp16 import separate_linear_bias

    separate_linear_bias(pipe.text_encoder)
    separate_linear_bias(pipe.text_encoder_2)
    return sdxl_base_lora.apply_fp16_unet(pipe, native_norm=True)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
