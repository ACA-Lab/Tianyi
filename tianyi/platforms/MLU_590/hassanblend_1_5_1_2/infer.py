"""Generate images with HassanBlend 1.5.1.2 on MLU590."""

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import (
    apply_fp16_bias,
    generate_with_a100_latents,
    prepare_runtime,
)


def load_pipeline(config):
    from tianyi.models.hassanblend_1_5_1_2 import infer

    pipe = infer.load_pipeline(config, device="mlu:0")
    use_fp16_group_norm(pipe.unet)
    use_fp16_group_norm(pipe.vae)
    return apply_fp16_bias(pipe)


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.hassanblend_1_5_1_2 import infer

    run_cli(
        load_pipeline,
        infer.CONFIG,
        __doc__,
        generate=generate_with_a100_latents,
        sampling_overrides={"generator_device": "mlu:0"},
    )
