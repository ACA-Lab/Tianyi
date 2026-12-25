"""Generate images with Vintedois Diffusion v0.2 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import apply_fp16_bias, prepare_runtime
from tianyi.platforms.MLU_590.sd_ancestral import generate
from tianyi.platforms.MLU_590.sd_fp16 import separate_linear_bias

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/vintedois_diffusion_v0_2/config.json"
)


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.vintedois_diffusion_v0_2.infer import load_pipeline as load_sd

    pipe = load_sd(config, device="mlu:0")
    separate_linear_bias(pipe.text_encoder)
    separate_linear_bias(pipe.unet)
    return apply_fp16_bias(pipe)


def ancestral_noise(seed, counter, count):
    # Each 512 × 512 latent draw advances the A100 generator by four words.
    values, _ = normal_noise(seed, count, offset=4 * counter)
    return values + 0.0


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=partial(generate, noise_fn=ancestral_noise),
        sampling_overrides={"generator_device": "mlu:0"},
    )
