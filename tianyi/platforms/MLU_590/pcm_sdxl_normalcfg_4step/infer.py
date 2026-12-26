"""Generate images with the four-step PCM adapter on MLU590."""

from unittest.mock import patch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run


def load_pipeline(config):
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.pcm_sdxl_normalcfg_4step.infer import load_pipeline as load_pcm

    with (
        patch.object(lora, "is_bnb_available", return_value=False),
        patch.object(lora, "is_bnb_4bit_available", return_value=False),
    ):
        return load_pcm(config, device="mlu:0")


if __name__ == "__main__":
    run(
        "pcm_sdxl_normalcfg_4step",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
