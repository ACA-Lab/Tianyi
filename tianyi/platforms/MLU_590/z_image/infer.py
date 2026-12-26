"""Generate an image with Z-Image on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def generate(pipe, prompt, *, seed, **sampling):
    prepare = pipe.prepare_latents

    def draw(*args, **kwargs):
        # Advance the MLU generator and use the A100 layout for the initial noise.
        native = prepare(*args, **kwargs)
        noise, _ = normal_noise(seed, native.numel())
        return torch.from_numpy(noise).reshape(native.shape).to(native)

    with patch.object(pipe, "prepare_latents", draw):
        return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.z_image.infer import load_pipeline
    from tianyi.platforms.MLU_590.z_image_rope import install_complex_cpu

    install_complex_cpu()
    run_cli(
        partial(load_pipeline, device="mlu:0", threads=4),
        Path(__file__).resolve().parents[3] / "models/z_image/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
