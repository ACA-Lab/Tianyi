"""Generate illustrations with Dreamlike Anime 1.0 on MLU590."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/dreamlike_anime_1_0/config.json"


def load_mlu_pipeline(config):
    torch.set_num_threads(4)
    set_precision()
    return load_pipeline(config, device="mlu:0")


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    noise = normal_noise(seed % 2**64, 0, 16_384).astype("<f2").reshape(1, 4, 64, 64)
    latents = torch.from_numpy(noise).to(generator_device)
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    run_cli(
        load_mlu_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
