"""Generate images with Realistic Vision V3.0 VAE on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler

from tianyi.models.realistic_vision import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    noise = PhiloxNoise(seed)
    shape = (1, 4, sampling["height"] // 8, sampling["width"] // 8)
    latents = noise(shape, device="npu:0", dtype=pipe.unet.dtype)

    def draw(shape, *, generator, device, dtype):
        return noise(shape, device=device, dtype=dtype)

    with patch.object(euler, "randn_tensor", draw):
        return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/realistic_vision_v3_0_vae/config.json"
    )
    run_cli(partial(load_pipeline, device="npu:0"), config, __doc__, generate=generate)
