"""Generate anime armor illustrations on MLU590."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/sd_anime_futuristic_armor/config.json"
)


def load_mlu_pipeline(config):
    set_precision()
    return load_single_file(config, device="mlu:0", scheduler_class=DDIMScheduler)


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    noise = normal_noise(seed % 2**64, 0, 16_384).astype("<f2").reshape(1, 4, 64, 64)
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    generator.set_offset(4)
    return pipe(
        prompt=prompt,
        generator=generator,
        latents=torch.from_numpy(noise).to(generator_device),
        **sampling,
    ).images[0]


if __name__ == "__main__":
    run_cli(
        load_mlu_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
