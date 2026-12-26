"""Generate images with Qwen-Image-2512 on one MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.qwen_image.infer import load_pipeline


def generate(pipe, prompt, *, seed, **sampling):
    height = sampling["height"] // pipe.vae_scale_factor
    width = sampling["width"] // pipe.vae_scale_factor
    channels = pipe.transformer.config.in_channels // 4
    noise, _ = normal_noise(seed, channels * height * width)
    # The A100 sampler adds the mean before casting, clearing negative zeros.
    noise += 0.0
    latents = pipe._pack_latents(
        torch.from_numpy(noise).bfloat16(), 1, channels, height, width
    )
    return generate_image(pipe, prompt, seed=seed, latents=latents, **sampling)


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, num_threads=4),
        Path(__file__).resolve().parents[3] / "models/qwen_image_2512/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
