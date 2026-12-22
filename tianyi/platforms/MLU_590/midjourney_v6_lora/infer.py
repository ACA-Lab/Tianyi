"""Run the Midjourney v6 LoRA on Stable Diffusion 1.5 with MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import (
    apply_fp16_bias,
    generate_with_a100_latents,
    prepare_runtime,
)

CONFIG = Path(__file__).resolve().parents[3] / "models/midjourney_v6_lora/config.json"


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.midjourney_v6_lora import infer

    pipe = infer.load_pipeline(config, device="mlu:0")
    use_fp16_group_norm(pipe.unet)
    use_fp16_group_norm(pipe.vae)
    return apply_fp16_bias(pipe)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate_with_a100_latents,
        sampling_overrides={"generator_device": "mlu:0"},
    )
