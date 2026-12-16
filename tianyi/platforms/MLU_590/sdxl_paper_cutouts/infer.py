"""Generate paper cutouts with SDXL on MLU590."""

from unittest.mock import patch

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run


def load_pipeline(config):
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.sdxl_lora import load_pipeline as load_sdxl

    with (
        patch.object(lora, "is_bnb_available", return_value=False),
        patch.object(lora, "is_bnb_4bit_available", return_value=False),
    ):
        pipe = load_sdxl(config, device="mlu:0", safety_checker=None)
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    return pipe


if __name__ == "__main__":
    run(
        "sdxl_paper_cutouts",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
