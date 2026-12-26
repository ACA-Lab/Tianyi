"""Generate images with Realistic Vision V3.0 VAE on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/realistic_vision_v3_0_vae/config.json"
)


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.realistic_vision import load_pipeline as load_realistic_vision

    return load_realistic_vision(config, device="mlu:0")


def generate(pipe, prompt, *, seed, **sampling):
    from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
    from diffusers.schedulers import scheduling_euler_ancestral_discrete

    randn = pipeline_stable_diffusion.randn_tensor
    counter = 0

    def draw(*args, **kwargs):
        nonlocal counter
        # Advance the MLU generator for the initial latent and each Euler step.
        sample = randn(*args, **kwargs)
        values = normal_noise(seed % 2**64, counter, sample.numel(), round_words=True)
        counter += 1
        noise = torch.from_numpy(values.astype("float16").reshape(sample.shape))
        return noise.to(sample.device)

    with (
        patch.object(pipeline_stable_diffusion, "randn_tensor", draw),
        patch.object(scheduling_euler_ancestral_discrete, "randn_tensor", draw),
    ):
        return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
