"""Generate 1024 × 1024 images with Z-Anime on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_anime.infer import load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def generate(pipe, prompt, *, seed, generator_device, **sampling):
    latents = torch.from_numpy(normal_block(seed, (1, 16, 128, 128), 0))
    return pipe(prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    use_fp32()
    config = Path(__file__).resolve().parents[3] / "models/z_anime/config.json"
    run_cli(partial(load_pipeline, device="npu:0"), config, __doc__, generate=generate)
