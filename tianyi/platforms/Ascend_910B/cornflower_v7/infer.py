"""Run Cornflower v7 with separate initial and ancestral noise streams."""

from functools import partial
from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.schedulers import scheduling_k_dpm_2_ancestral_discrete as kdpm

from tianyi.models.cornflower_v7.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise, initial_noise


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, eta_noise_seed_delta, **sampling):
    latents = initial_noise(seed, sampling["height"], sampling["width"])
    ancestral = torch.Generator("cpu").manual_seed(seed + eta_noise_seed_delta)
    offsets = count()

    def draw(shape, **kwargs):
        return draw_noise(shape, counter=next(offsets), **kwargs)

    with patch.object(kdpm, "randn_tensor", draw):
        return pipe(
            prompt,
            latents=latents.to(pipe.unet.device),
            generator=ancestral,
            **sampling,
        ).images[0]


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[3] / "models/cornflower_v7/config.json"
    run_cli(partial(load_pipeline, device="npu:0"), config, __doc__, generate=generate)
