"""Generate images with TCD SDXL LoRA on MLU590."""

import sys

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_base_lora import apply_fp16_unet
from tianyi.platforms.MLU_590.sdxl_philox import generate


def load_pipeline(config):
    from tianyi.models.tcd_sdxl_lora_h1t import infer

    return apply_fp16_unet(infer.load_pipeline(config, device="mlu:0"))


if __name__ == "__main__":
    sys.modules.update(apex=None, bitsandbytes=None)
    prepare_runtime()
    from tianyi.models.tcd_sdxl_lora_h1t import infer

    run_cli(
        load_pipeline,
        infer.CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
